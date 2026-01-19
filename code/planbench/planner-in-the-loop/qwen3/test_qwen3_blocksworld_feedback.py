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
from typing import Dict, Any, List, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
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
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--lora_dir", type=str, required=True)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_context_tokens", type=int, default=12000)
    p.add_argument("--total_token_budget", type=int, default=16384)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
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
DOMAIN_RE = re.compile(r"\(domain\s+([^\s\)]+)", re.I)


def parse_domain_name(domain_pddl: str) -> str:
    m = DOMAIN_RE.search(domain_pddl)
    return (m.group(1) if m else "DOMAIN").upper()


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


def build_user_parse_feedback(domain_pddl: str, problem_nl: str, last_pddl: str, excerpt: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_pddl}\n\n"
        "Planner feedback:\n"
        f"{excerpt}\n\n"
        "Instruction:\n"
        "Fix syntax and output ONLY one valid PDDL problem."
    )


def build_user_unsolved_feedback(domain_pddl: str, problem_nl: str, last_pddl: str,
                                 status: str, code: int, t: float) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_pddl}\n\n"
        "Planner status:\n"
        f"{status} (exit_code={code}, time={t:.1f}s)\n\n"
        "Instruction:\n"
        "Revise minimally and output ONLY one valid PDDL problem."
    )


def load_model(base: str, lora: str, device: str, dtype: torch.dtype, merge: bool):
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto" if device == "cuda" else None,
    )
    model = PeftModel.from_pretrained(model, lora)
    if merge:
        model = model.merge_and_unload()
    if device == "cpu":
        model.to("cpu")
    model.eval()
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    return tok, model


def generate(tok, model, system_prompt: str, user_text: str,
             max_ctx: int, max_new: int, budget: int):
    conv = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=max_ctx, add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    eff_new = min(max_new, max(1, budget - input_len - 1))
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=eff_new,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
            repetition_penalty=1.0,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    raw = tok.decode(out[0, input_len:], skip_special_tokens=True)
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
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            f.write("\n[TIMEOUT]\n")
            rc = 124
    dt = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="ignore")
    if rc == 124:
        status = "timeout"
    elif re.search(r"Could not parse|Syntax error|Missing '\)'", text, re.I):
        status = "could_not_parse"
    elif re.search(r"Solution found\.", text):
        status = "solution_found"
    elif rc != 0:
        status = "error"
    else:
        status = "unsolved"
    return status, rc, dt, log


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device, dtype = pick_device_and_dtype(None if args.device == "auto" else args.device)
    tok, model = load_model(args.base_model, args.lora_dir, device, dtype, args.merge_lora)

    out_root = Path(args.out_root)
    ensure_dir(out_root)
    fd_root = Path(args.fd_root)

    items = []
    with Path(args.test_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            inp = obj.get("input", {})
            items.append({
                "domain_pddl": inp.get("domain_pddl", ""),
                "domain_nl": inp.get("domain_nl", ""),
                "problem_nl": inp.get("problem_nl", ""),
                "true_pddl": obj.get("output", ""),
                "meta_id": str(obj.get("meta", {}).get("id", "")),
            })

    for idx, it in enumerate(items, 1):
        fp = fingerprint(it["domain_pddl"], it["domain_nl"], it["problem_nl"])
        folder = out_root / f"{idx:06d}_{slugify(parse_domain_name(it['domain_pddl']))}_id{it['meta_id']}_{fp[:8]}"
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(it["domain_pddl"])
        (folder / "true_answer.pddl").write_text(it["true_pddl"])

        conv_log = (folder / "conversation.jsonl").open("w", encoding="utf-8")

        user = build_user_initial(it["domain_pddl"], it["domain_nl"], it["problem_nl"])
        prompt, raw, clean = generate(tok, model, args.system_prompt, user,
                                      args.max_context_tokens, args.max_new_tokens, args.total_token_budget)

        try_dir = folder / "try1"
        ensure_dir(try_dir)
        (try_dir / "problem.pddl").write_text(clean)
        (try_dir / "raw_output.txt").write_text(raw)
        conv_log.write(json.dumps({"attempt": 1}) + "\n")

        last_pddl, last_raw = clean, raw
        durations = []
        final_status, final_exit = "unknown", 0

        for attempt in range(1, args.max_retries + 1):
            status, rc, dt, log = run_fd(fd_root, folder / f"try{attempt}", args.fd_timeout_s)
            durations.append(dt)
            if status == "solution_found" or attempt >= args.max_retries:
                final_status, final_exit = status, rc
                break
            if status == "could_not_parse":
                excerpt = log.read_text()[-1500:]
                user = build_user_parse_feedback(it["domain_pddl"], it["problem_nl"], last_pddl, excerpt)
            else:
                user = build_user_unsolved_feedback(it["domain_pddl"], it["problem_nl"], last_pddl, status, rc, dt)
            prompt, raw, clean = generate(tok, model, args.system_prompt, user,
                                          args.max_context_tokens, args.max_new_tokens, args.total_token_budget)
            ndir = folder / f"try{attempt+1}"
            ensure_dir(ndir)
            (ndir / "problem.pddl").write_text(clean)
            (ndir / "raw_output.txt").write_text(raw)
            last_pddl, last_raw = clean, raw

        (folder / "final_output.pddl").write_text(last_pddl)
        (folder / "final_full_output.txt").write_text(last_raw)
        (folder / "final_report.txt").write_text(
            "\n".join([
                f"status={final_status}",
                f"exit_code={final_exit}",
                "durations_s=" + ",".join(f"{d:.1f}" for d in durations),
            ])
        )
        conv_log.close()


if __name__ == "__main__":
    main()
