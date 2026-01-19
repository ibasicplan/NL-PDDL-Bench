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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--lora_dir", type=str, default=None)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_context_tokens", type=int, default=11000)
    p.add_argument("--max_new_tokens", type=int, default=8192)
    p.add_argument("--total_token_budget", type=int, default=16384)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--fd_root", type=str, required=True)
    p.add_argument("--fd_timeout_s", type=int, default=1800)
    p.add_argument("--max_retries", type=int, default=5)
    return p.parse_args()


def pick_device_and_dtype(force: Optional[str] = None) -> Tuple[str, torch.dtype]:
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu", torch.float32


FENCE_RE = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)
DOMAIN_RE = re.compile(r"\(\s*domain\s+([^) \t\n]+)\s*\)", re.I)
PROBLEM_RE = re.compile(r"\(\s*problem\s+([^) \t\n]+)\s*\)", re.I)


def normalize_eol(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def _normalize(s: str) -> str:
    return normalize_eol(s).strip()


def fingerprint(*parts: str) -> str:
    h = hashlib.sha256()
    h.update("\u241E".join(_normalize(p) for p in parts).encode("utf-8"))
    return h.hexdigest()


def slugify(text: Optional[str]) -> str:
    t = re.sub(r"\s+", "-", (text or "").strip())
    t = re.sub(r"[^A-Za-z0-9_\-]+", "", t)
    return t or "unknown"


def extract_domain_name(domain_pddl: str) -> str:
    m = DOMAIN_RE.search(domain_pddl or "")
    return m.group(1) if m else "unknown"


def extract_problem_name(pddl_text: str) -> Optional[str]:
    m = PROBLEM_RE.search(pddl_text or "")
    return m.group(1) if m else None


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


def load_model_and_tokenizer(base_dir: str, lora_dir: Optional[str],
                             device: str, dtype: torch.dtype, merge: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=dtype, trust_remote_code=True, device_map=device_map
    )

    if lora_dir:
        if not _PEFT_AVAILABLE:
            raise RuntimeError("LoRA requested but PEFT is not available")
        model = PeftModel.from_pretrained(model, lora_dir)
        if merge:
            model = model.merge_and_unload()

    if device == "cpu":
        model.to("cpu")

    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model


def greedy_generate(tokenizer, model, system_prompt: str, user_text: str,
                    max_ctx: int, max_new: int, budget: int) -> Tuple[str, str, str]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_ctx
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    eff_new = min(max_new, max(1, budget - input_len - 1))
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=eff_new,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen = outputs[0, input_len:]
    raw = tokenizer.decode(gen, skip_special_tokens=True)
    return prompt_text, raw, extract_pddl_only(raw)


def run_fd(fd_root: Path, try_dir: Path, timeout_s: int) -> Tuple[str, int, float, Path]:
    dom = try_dir.parent / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log = try_dir / "fd.log"
    plan_prefix = try_dir / "plan"

    start = time.time()
    cmd = [
        str(fd_root / "fast-downward.py"),
        "--alias", "lama-first",
        "--plan-file", str(plan_prefix),
        str(dom), str(prob)
    ]
    with log.open("w", encoding="utf-8") as f:
        try:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            f.write("TIMEOUT\n")

    dt = time.time() - start
    text = log.read_text(encoding="utf-8", errors="ignore")

    if rc == 124:
        status = "timeout"
    elif re.search(r"Could not parse|Syntax error|Missing", text, re.I):
        status = "could_not_parse"
    elif re.search(r"Solution found\.", text):
        status = "solution_found"
    elif rc != 0:
        status = "error"
    else:
        status = "unsolved"

    return status, rc, dt, log


def build_user_initial(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Domain NL:\n"
        f"{domain_nl}\n\n"
        "Problem:\n"
        f"{problem_nl}\n\n"
        "Instruction:\n"
        "Output ONLY one valid PDDL problem starting with (define)."
    )


def build_user_feedback(domain_pddl: str, problem_nl: str, last_problem: str,
                        status: str, rc: int, dt: float, excerpt: Optional[str] = None) -> str:
    body = (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem:\n"
        f"{problem_nl}\n\n"
        "Previous PDDL:\n"
        f"{last_problem}\n\n"
    )
    if excerpt:
        body += f"Planner feedback:\n{excerpt}\n\n"
    else:
        body += f"Planner status: {status} (exit_code={rc}, time={dt:.1f}s)\n\n"
    body += "Instruction:\nOutput ONLY one valid PDDL problem starting with (define)."
    return body


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    force = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(force)
    tokenizer, model = load_model_and_tokenizer(
        args.base_model, args.lora_dir, device, dtype, args.merge_lora
    )

    test_path = Path(args.test_jsonl)
    out_root = Path(args.out_root)
    fd_root = Path(args.fd_root)
    ensure_dir(out_root)

    rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    for idx, obj in enumerate(rows, 1):
        inp = obj.get("input", {})
        dom_pddl = inp.get("domain_pddl", "")
        dom_nl = inp.get("domain_nl", "")
        prob_nl = inp.get("problem_nl", "")
        true_pddl = obj.get("output", "")
        meta = obj.get("meta", {})
        sid = str(meta.get("id") or "")

        domain = slugify(extract_domain_name(dom_pddl))
        tail = sid or hashlib.sha1(fingerprint(dom_pddl, dom_nl, prob_nl).encode()).hexdigest()[:8]
        folder = out_root / f"{idx:06d}_{domain}_{tail}"
        ensure_dir(folder)

        (folder / "domain.pddl").write_text(dom_pddl)
        (folder / "true_answer.pddl").write_text(true_pddl)

        conv_log = folder / "conversation.jsonl"
        last_problem = ""
        last_raw = ""
        durations = []
        final_status = "unknown"
        final_exit = 0

        with conv_log.open("w", encoding="utf-8") as clog:
            user = build_user_initial(dom_pddl, dom_nl, prob_nl)
            ptxt, raw, clean = greedy_generate(
                tokenizer, model, args.system_prompt, user,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget
            )
            tdir = folder / "try1"
            ensure_dir(tdir)
            (tdir / "problem.pddl").write_text(clean)
            last_problem, last_raw = clean, raw

            for attempt in range(1, args.max_retries + 1):
                status, rc, dt, logp = run_fd(fd_root, tdir, args.fd_timeout_s)
                durations.append(dt)
                if status == "solution_found" or attempt == args.max_retries:
                    final_status, final_exit = status, rc
                    break
                excerpt = None
                if status == "could_not_parse":
                    excerpt = logp.read_text(encoding="utf-8", errors="ignore")[-1500:]
                user = build_user_feedback(dom_pddl, prob_nl, last_problem, status, rc, dt, excerpt)
                tdir = folder / f"try{attempt+1}"
                ensure_dir(tdir)
                _, raw, clean = greedy_generate(
                    tokenizer, model, args.system_prompt, user,
                    args.max_context_tokens, args.max_new_tokens, args.total_token_budget
                )
                (tdir / "problem.pddl").write_text(clean)
                last_problem, last_raw = clean, raw

        (folder / "final_output.pddl").write_text(last_problem)
        (folder / "final_full_output.txt").write_text(last_raw)
        (folder / "final_report.txt").write_text(
            f"status={final_status}\nexit_code={final_exit}\n"
            f"durations_s={','.join(f'{d:.1f}' for d in durations)}\n"
        )

    print(f"Done. Output at {out_root}")


if __name__ == "__main__":
    main()
