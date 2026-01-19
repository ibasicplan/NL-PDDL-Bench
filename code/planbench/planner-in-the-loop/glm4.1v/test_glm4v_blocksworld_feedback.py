#!/usr/bin/env python3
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
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--lora_dir", type=str, required=True)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--use_instruction_as_system", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_context_tokens", type=int, default=11000)
    p.add_argument("--total_token_budget", type=int, default=12288)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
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


def normalize_eol(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")


def slugify(text: Optional[str]) -> str:
    t = re.sub(r"\s+", "-", (text or "").strip())
    t = re.sub(r"[^A-Za-z0-9_\-]+", "", t)
    return t or "unknown"


FENCE_RE = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)
PARSE_PAT = re.compile(r"(Could not parse task file|Syntax error|Parse error)", re.I)
SOLVED_PAT = re.compile(r"Solution found\.", re.I)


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


def parse_domain_name(domain_pddl: str) -> str:
    m = re.search(r"\(define\s*\(\s*domain\s+([^) \t\r\n]+)\)", domain_pddl, re.I)
    return m.group(1) if m else "unknown"


def build_user_initial(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    return (
        "Domain PDDL:\n" + domain_pddl + "\n\n"
        "Domain NL:\n" + domain_nl + "\n\n"
        "Problem:\n" + problem_nl + "\n\n"
        "Instruction:\n"
        "Output ONLY one valid PDDL problem starting with (define)."
    )


def build_user_feedback(domain_pddl: str, problem_nl: str, last_pddl: str, feedback: str) -> str:
    return (
        "Domain PDDL:\n" + domain_pddl + "\n\n"
        "Problem:\n" + problem_nl + "\n\n"
        "Previous PDDL:\n" + last_pddl + "\n\n"
        "Planner feedback:\n" + feedback + "\n\n"
        "Instruction:\n"
        "Fix the problem and output ONLY one valid PDDL s-expression."
    )


def render_prompt(tokenizer, processor, system_prompt: str, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]
    if processor is not None and hasattr(processor, "apply_chat_template"):
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_model(base_dir: str, lora_dir: str, device: str, dtype: torch.dtype, merge: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    processor = None
    try:
        processor = AutoProcessor.from_pretrained(base_dir, trust_remote_code=True)
    except Exception:
        pass

    device_map = "auto" if device == "cuda" else None
    model = Glm4vForConditionalGeneration.from_pretrained(
        base_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=device_map,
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


def generate(tokenizer, processor, model, system_prompt, user_text, max_ctx, max_new, budget):
    prompt = render_prompt(tokenizer, processor, system_prompt, user_text)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_ctx,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]
    allowed = max(1, budget - in_len - 1)
    eff_new = min(max_new, allowed)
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
    gen_ids = out[0, in_len:]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
    clean = extract_pddl_only(raw)
    return prompt, raw, clean


def run_fd(fd_root: Path, work_dir: Path, timeout_s: int):
    dom = work_dir.parent / "domain.pddl"
    prob = work_dir / "problem.pddl"
    log = work_dir / "fd.log"
    plan_prefix = work_dir / "plan"
    cmd = [
        str(fd_root / "fast-downward.py"),
        "--alias", "lama-first",
        "--plan-file", str(plan_prefix),
        str(dom), str(prob),
    ]
    t0 = time.time()
    try:
        with log.open("w") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        log.write_text("TIMEOUT\n")
        return "timeout", 124, time.time() - t0, log
    txt = log.read_text(errors="ignore")
    if PARSE_PAT.search(txt):
        return "parse_error", rc, time.time() - t0, log
    if SOLVED_PAT.search(txt):
        return "solved", rc, time.time() - t0, log
    if rc != 0:
        return "error", rc, time.time() - t0, log
    return "unsolved", rc, time.time() - t0, log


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

    out_root = Path(args.out_root)
    fd_root = Path(args.fd_root)
    ensure_dir(out_root)

    rows = [json.loads(l) for l in Path(args.test_jsonl).read_text().splitlines() if l.strip()]

    for idx, obj in enumerate(rows, 1):
        inp = obj.get("input", {})
        dom_pddl = inp.get("domain_pddl", "")
        dom_nl = inp.get("domain_nl", "")
        prob_nl = inp.get("problem_nl", "")
        true_pddl = obj.get("output", "")
        instruction = obj.get("instruction", "")
        sys_prompt = instruction.strip() if args.use_instruction_as_system and instruction else args.system_prompt

        dom_name = slugify(parse_domain_name(dom_pddl))
        h = hashlib.sha1((dom_pddl + dom_nl + prob_nl).encode()).hexdigest()[:8]
        folder = out_root / f"{idx:06d}_{dom_name}_{h}"
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(dom_pddl)
        (folder / "true_answer.pddl").write_text(true_pddl)

        last_clean = ""
        last_raw = ""
        durations = []
        status = "unknown"
        code = 0

        for attempt in range(1, args.max_retries + 1):
            tdir = folder / f"try{attempt}"
            ensure_dir(tdir)
            if attempt == 1:
                user = build_user_initial(dom_pddl, dom_nl, prob_nl)
            else:
                feedback = (tdir.parent / f"try{attempt-1}" / "fd.log").read_text(errors="ignore")
                user = build_user_feedback(dom_pddl, prob_nl, last_clean, feedback[-1500:])

            prompt, raw, clean = generate(
                tokenizer, processor, model,
                sys_prompt, user,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget,
            )
            (tdir / "problem.pddl").write_text(clean)
            (tdir / "raw_output.txt").write_text(raw)

            status, code, dt, _ = run_fd(fd_root, tdir, args.fd_timeout_s)
            durations.append(dt)
            if status == "solved":
                last_clean = clean
                last_raw = raw
                break
            last_clean = clean
            last_raw = raw

        (folder / "final_output.pddl").write_text(last_clean)
        (folder / "final_full_output.txt").write_text(last_raw)
        (folder / "final_report.txt").write_text(
            "status=" + status + "\n"
            "exit_code=" + str(code) + "\n"
            "durations_s=" + ",".join(f"{d:.1f}" for d in durations)
        )

    print("Done.")


if __name__ == "__main__":
    main()
