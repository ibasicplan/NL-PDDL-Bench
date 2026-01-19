#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import time
import hashlib
import random
import subprocess
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from peft import PeftModel
    _PEFT_AVAILABLE = True
except Exception:
    _PEFT_AVAILABLE = False


DEFAULT_SYSTEM_PROMPT = (
    "You are a PDDL planning expert. "
    "Given the domain definition and a natural-language problem description, "
    "write the correct PDDL problem file.\n"
    "Rules:\n"
    "- Output ONLY one valid PDDL s-expression starting with \"(define\".\n"
    "- No explanations or comments. No code fences. No extra text.\n"
    "- All objects used in :init/:goal must be declared in :objects with correct types.\n"
    "- Facts must use predicates declared in the domain with correct arity/types."
)

FENCE_RE = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--lora_dir", type=str, required=True)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--max_context_tokens", type=int, default=12000)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--total_token_budget", type=int, default=16384)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--fd_root", type=str, required=True)
    p.add_argument("--fd_timeout_s", type=int, default=1800)
    p.add_argument("--max_retries", type=int, default=5)
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])
    return p.parse_args()


def normalize_eol(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")


def fingerprint(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    h = hashlib.sha256()
    payload = "\u241E".join(
        [normalize_eol(domain_pddl).strip(),
         normalize_eol(domain_nl).strip(),
         normalize_eol(problem_nl).strip()]
    )
    h.update(payload.encode("utf-8"))
    return h.hexdigest()


def slugify(text: Optional[str]) -> str:
    t = re.sub(r"\s+", "-", (text or "").strip())
    t = re.sub(r"[^A-Za-z0-9_\-]+", "", t)
    return t or "unknown"


def extract_pddl_only(text: str) -> str:
    t = normalize_eol(text).strip()
    if not t:
        return ""
    m = FENCE_RE.search(t)
    if m:
        t = m.group(1).strip()
    m2 = DEFINE_RE.search(t)
    if m2:
        s = t[m2.start():]
        depth = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return s[: i + 1].strip()
        last = s.rfind(")")
        if last != -1:
            return s[: last + 1].strip()
    return t


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def is_domain_dir(d: Path) -> bool:
    return (d / "domain.pddl").is_file() and (d / "domain_encoding.txt").is_file()


def build_user_initial(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Domain NL:\n"
        f"{domain_nl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Instruction:\n"
        "Output ONLY one valid PDDL problem starting with (define)."
    )


def build_user_feedback_parse(domain_pddl: str, problem_nl: str, last_problem: str, excerpt: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_problem}\n\n"
        "Planner feedback:\n"
        f"{excerpt}\n\n"
        "Instruction:\n"
        "Fix syntax and output ONLY one valid PDDL problem."
    )


def build_user_feedback_unsolved(domain_pddl: str, problem_nl: str, last_problem: str,
                                 status: str, code: int, dur: float) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_problem}\n\n"
        f"Planner status: {status} (code={code}, time={dur:.1f}s)\n\n"
        "Instruction:\n"
        "Revise minimally and output ONLY one valid PDDL problem."
    )


def index_meta_for_test(data_root: Path, diffs: List[int], fps: Set[str]):
    meta = {}
    for dom in data_root.iterdir():
        if not is_domain_dir(dom):
            continue
        dom_pddl = (dom / "domain.pddl").read_text(encoding="utf-8")
        dom_nl = (dom / "domain_encoding.txt").read_text(encoding="utf-8")
        for d in diffs:
            fd = dom / f"problem{d}_fd"
            if not fd.is_dir():
                continue
            for nl in fd.glob("p*_nl.txt"):
                prob_nl = nl.read_text(encoding="utf-8")
                fp = fingerprint(dom_pddl, dom_nl, prob_nl)
                if fp in fps:
                    meta[fp] = (dom.name, d, nl.stem)
    return meta


def pick_device_and_dtype(force: Optional[str]):
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu", torch.float32


def load_model_and_tokenizer(base, lora, device, dtype, merge):
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=dtype, trust_remote_code=True,
        device_map="auto" if device == "cuda" else None
    )
    if lora:
        if not _PEFT_AVAILABLE:
            raise RuntimeError("peft not available")
        model = PeftModel.from_pretrained(model, lora)
        if merge:
            model = model.merge_and_unload()
    if device == "cpu":
        model.to("cpu")
    model.eval()
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    return tok, model


@torch.no_grad()
def greedy_generate(tok, model, sys_prompt, user_text, max_ctx, max_new, budget):
    conv = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]
    prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=max_ctx, add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]
    eff_new = min(max_new, max(1, budget - in_len - 1))
    out = model.generate(
        **inputs,
        max_new_tokens=eff_new,
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    raw = tok.decode(out[0, in_len:], skip_special_tokens=True)
    return prompt, raw, extract_pddl_only(raw)


def run_fd(fd_root: Path, try_dir: Path, timeout_s: int):
    dom = try_dir.parent / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log = try_dir / "fd.log"
    plan = try_dir / "plan"
    t0 = time.time()
    with log.open("w", encoding="utf-8") as f:
        try:
            p = subprocess.run(
                [str(fd_root / "fast-downward.py"), "--alias", "lama-first",
                 "--plan-file", str(plan), str(dom), str(prob)],
                stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n")
            rc = 124
    dt = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="ignore")
    if rc == 124:
        return "timeout", rc, dt, log
    if re.search(r"parse|syntax", text, re.I):
        return "could_not_parse", rc, dt, log
    if "Solution found" in text:
        return "solution_found", rc, dt, log
    return "unsolved", rc, dt, log


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device, dtype = pick_device_and_dtype(None if args.device == "auto" else args.device)
    tokenizer, model = load_model_and_tokenizer(
        args.base_model, args.lora_dir, device, dtype, args.merge_lora
    )

    test_path = Path(args.test_jsonl)
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    fd_root = Path(args.fd_root)
    ensure_dir(out_root)

    items = []
    fps = set()
    for line in test_path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        _in = obj["input"]
        fp = fingerprint(_in["domain_pddl"], _in["domain_nl"], _in["problem_nl"])
        items.append((fp, _in, obj["output"]))
        fps.add(fp)

    meta = index_meta_for_test(data_root, args.diffs, fps)

    for i, (fp, _in, gt) in enumerate(items, 1):
        dom, diff, base = meta.get(fp, (None, None, None))
        name = f"{i:06d}_{slugify(dom)}_d{diff if diff else '??'}_{hashlib.sha1(fp.encode()).hexdigest()[:8]}"
        folder = out_root / name
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(_in["domain_pddl"], encoding="utf-8")
        (folder / "true_answer.pddl").write_text(gt, encoding="utf-8")

        last_problem = ""
        last_raw = ""
        for attempt in range(1, args.max_retries + 1):
            tdir = folder / f"try{attempt}"
            ensure_dir(tdir)
            if attempt == 1:
                user = build_user_initial(_in["domain_pddl"], _in["domain_nl"], _in["problem_nl"])
            else:
                user = build_user_feedback_unsolved(_in["domain_pddl"], _in["problem_nl"],
                                                     last_problem, status, rc, dt)
            _, raw, clean = greedy_generate(
                tokenizer, model, args.system_prompt, user,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget
            )
            (tdir / "problem.pddl").write_text(clean, encoding="utf-8")
            status, rc, dt, _ = run_fd(fd_root, tdir, args.fd_timeout_s)
            last_problem, last_raw = clean, raw
            if status == "solution_found":
                break

        (folder / "final_output.pddl").write_text(last_problem, encoding="utf-8")
        (folder / "final_full_output.txt").write_text(last_raw, encoding="utf-8")


if __name__ == "__main__":
    main()
