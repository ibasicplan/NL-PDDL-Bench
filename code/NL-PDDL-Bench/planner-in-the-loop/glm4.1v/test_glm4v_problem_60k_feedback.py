#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import time
import hashlib
import random
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set

import torch
from transformers import AutoTokenizer, AutoProcessor
from transformers import Glm4vForConditionalGeneration
from peft import PeftModel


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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--lora_dir", type=str, required=True)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_context_tokens", type=int, default=11000)
    p.add_argument("--total_token_budget", type=int, default=12288)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])
    p.add_argument("--fd_root", type=str, required=True)
    p.add_argument("--fd_timeout_s", type=int, default=1800)
    p.add_argument("--max_retries", type=int, default=5)
    return p.parse_args()


def pick_device_and_dtype(force: Optional[str]) -> Tuple[str, torch.dtype]:
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu", torch.float32


def normalize_eol(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")


def _normalize(s: str) -> str:
    return normalize_eol(s).strip()


def fingerprint(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    h = hashlib.sha256()
    h.update("\u241E".join([_normalize(domain_pddl), _normalize(domain_nl), _normalize(problem_nl)]).encode("utf-8"))
    return h.hexdigest()


def slugify(text: Optional[str]) -> str:
    t = re.sub(r"\s+", "-", (text or "").strip())
    t = re.sub(r"[^A-Za-z0-9_\-]+", "", t)
    return t or "unknown"


FENCE_RE = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)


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
                                 status: str, rc: int, dt: float) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_problem}\n\n"
        "Planner status:\n"
        f"{status} (exit_code={rc}, time={dt:.1f}s)\n\n"
        "Instruction:\n"
        "Revise minimally and output ONLY one valid PDDL problem."
    )


def render_prompt(tokenizer, processor, system_prompt: str, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]
    if processor and hasattr(processor, "apply_chat_template"):
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return "[gMASK]<sop><|system|>\n" + system_prompt + "<|user|>\n" + user_text + "<|assistant|>\n"


def load_model(base_dir: str, lora_dir: str, device: str, dtype: torch.dtype, merge: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=True)
    processor = AutoProcessor.from_pretrained(base_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    device_map = "auto" if device == "cuda" else None
    model = Glm4vForConditionalGeneration.from_pretrained(
        base_dir, torch_dtype=dtype, trust_remote_code=True, device_map=device_map
    )
    model = PeftModel.from_pretrained(model, lora_dir)
    if merge:
        model = model.merge_and_unload()
    if device == "cpu":
        model.to("cpu")
    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, processor, model


def greedy_generate(tokenizer, processor, model, system_prompt: str, user_text: str,
                    max_ctx: int, max_new: int, budget: int):
    prompt = render_prompt(tokenizer, processor, system_prompt, user_text)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                       truncation=True, max_length=max_ctx)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]
    eff_new = max(1, min(max_new, budget - in_len - 1))
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=eff_new,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
            repetition_penalty=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    raw = tokenizer.decode(out[0, in_len:], skip_special_tokens=True)
    return prompt, raw, extract_pddl_only(raw)


def run_fd(fd_root: Path, try_dir: Path, timeout_s: int):
    dom = try_dir.parent / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log = try_dir / "fd.log"
    plan_prefix = try_dir / "plan"
    t0 = time.time()
    cmd = [
        str(fd_root / "fast-downward.py"),
        "--alias", "lama-first",
        "--plan-file", str(plan_prefix),
        str(dom), str(prob),
    ]
    with log.open("w", encoding="utf-8") as f:
        try:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                               timeout=timeout_s, check=False)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            f.write("\n[TIMEOUT]\n")
            rc = 124
    dt = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="ignore")
    if rc == 124:
        return "timeout", rc, dt, log
    if re.search(r"parse|syntax", text, re.I):
        return "could_not_parse", rc, dt, log
    if re.search(r"Solution found\.", text):
        plans = list(try_dir.glob(f"{plan_prefix.name}*"))
        return ("solution_found" if plans else "unsolved"), rc, dt, log
    if rc != 0:
        return "error", rc, dt, log
    return "unsolved", rc, dt, log


def index_meta(data_root: Path, diffs: List[int], targets: Set[str]):
    meta = {}
    for dom in data_root.iterdir():
        if not is_domain_dir(dom):
            continue
        dom_pddl = (dom / "domain.pddl").read_text()
        dom_nl = (dom / "domain_encoding.txt").read_text()
        for d in diffs:
            fd = dom / f"problem{d}_fd"
            if not fd.is_dir():
                continue
            for nl in fd.glob("p*_nl.txt"):
                prob_nl = nl.read_text()
                fp = fingerprint(dom_pddl, dom_nl, prob_nl)
                if fp in targets and fp not in meta:
                    meta[fp] = (dom.name, d, nl.stem)
    return meta


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device, dtype = pick_device_and_dtype(None if args.device == "auto" else args.device)
    tokenizer, processor, model = load_model(
        args.base_model, args.lora_dir, device, dtype, args.merge_lora
    )
    test_path = Path(args.test_jsonl)
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    fd_root = Path(args.fd_root)
    ensure_dir(out_root)

    items = []
    targets = set()
    for line in test_path.read_text().splitlines():
        obj = json.loads(line)
        dom_pddl = obj["input"]["domain_pddl"]
        dom_nl = obj["input"]["domain_nl"]
        prob_nl = obj["input"]["problem_nl"]
        true_pddl = obj.get("output", "")
        fp = fingerprint(dom_pddl, dom_nl, prob_nl)
        items.append((fp, dom_pddl, dom_nl, prob_nl, true_pddl))
        targets.add(fp)

    meta = index_meta(data_root, args.diffs, targets)

    for idx, (fp, dom_pddl, dom_nl, prob_nl, true_pddl) in enumerate(items, 1):
        domain, diff, base = meta.get(fp, (None, None, None))
        folder = out_root / f"{idx:06d}_{slugify(domain)}_d{diff or 0:02d}_{base or fp[:8]}"
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(dom_pddl)
        (folder / "true_answer.pddl").write_text(true_pddl)

        last_problem = ""
        last_raw = ""
        last_dir = None
        durations = []
        status = "unknown"
        rc = 0

        for attempt in range(1, args.max_retries + 1):
            tdir = folder / f"try{attempt}"
            ensure_dir(tdir)
            if attempt == 1:
                user = build_user_initial(dom_pddl, dom_nl, prob_nl)
            else:
                if status == "could_not_parse":
                    excerpt = (last_dir / "fd.log").read_text()[-1500:]
                    user = build_user_feedback_parse(dom_pddl, prob_nl, last_problem, excerpt)
                else:
                    user = build_user_feedback_unsolved(dom_pddl, prob_nl, last_problem, status, rc, durations[-1])
            prompt, raw, clean = greedy_generate(
                tokenizer, processor, model,
                args.system_prompt, user,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget
            )
            (tdir / "problem.pddl").write_text(clean)
            last_problem, last_raw, last_dir = clean, raw, tdir
            status, rc, dt, _ = run_fd(fd_root, tdir, args.fd_timeout_s)
            durations.append(dt)
            if status == "solution_found":
                break

        (folder / "final_output.pddl").write_text(last_problem)
        (folder / "final_full_output.txt").write_text(last_raw)

    print(f"Done. Output at {out_root}")


if __name__ == "__main__":
    main()
