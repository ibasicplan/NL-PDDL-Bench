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
    p.add_argument("--data_root", type=str, required=True)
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
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])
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
        "Fix syntax strictly and output ONLY one valid PDDL problem s-expression."
    )


def build_user_feedback_unsolved(domain_pddl: str, problem_nl: str, last_problem: str, status: str, code: int, t: float) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_problem}\n\n"
        "Planner status:\n"
        f"{status} (exit_code={code}, time={t:.1f}s)\n\n"
        "Instruction:\n"
        "Revise minimally and output ONLY one valid PDDL problem."
    )


def index_meta_for_test(data_root: Path, diffs: List[int], target_fps: Set[str]) -> Dict[str, Tuple[str, int, Optional[str]]]:
    meta = {}
    for dom in data_root.iterdir():
        if not dom.is_dir() or not is_domain_dir(dom):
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
                if fp in target_fps and fp not in meta:
                    meta[fp] = (dom.name, d, nl.stem.replace("_nl", ""))
    return meta


def load_model_and_tokenizer(base_dir: str, lora_dir: Optional[str], device: str, dtype: torch.dtype, merge: bool):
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
            raise RuntimeError("peft not available")
        model = PeftModel.from_pretrained(model, lora_dir)
        if merge:
            model = model.merge_and_unload()
    if device == "cpu":
        model.to("cpu")
    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model


def greedy_generate(tokenizer, model, system_prompt: str, user_text: str, max_ctx: int, max_new: int, budget: int):
    conv = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    prompt = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_ctx)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    eff_new = min(max_new, max(1, budget - input_len - 1))
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=eff_new,
            do_sample=False,
            num_beams=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    raw = tokenizer.decode(out[0, input_len:], skip_special_tokens=True)
    return prompt, raw, extract_pddl_only(raw)


def run_fd(fd_root: Path, try_dir: Path, timeout_s: int):
    dom = try_dir.parent / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log = try_dir / "fd.log"
    plan_prefix = try_dir / "plan"
    t0 = time.time()
    cmd = [str(fd_root / "fast-downward.py"), "--alias", "lama-first", "--plan-file", str(plan_prefix), str(dom), str(prob)]
    with log.open("w", encoding="utf-8") as f:
        try:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            f.write("\n[TIMEOUT]\n")
            rc = 124
    dt = time.time() - t0
    txt = log.read_text(encoding="utf-8", errors="ignore")
    if rc == 124:
        return "timeout", rc, dt, log
    if re.search(r"Could not parse task file|Syntax error|Missing '\)'", txt, re.I):
        return "could_not_parse", rc, dt, log
    if re.search(r"Solution found\.", txt):
        return "solution_found", rc, dt, log
    if rc != 0:
        return "error", rc, dt, log
    return "unsolved", rc, dt, log


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device, dtype = pick_device_and_dtype(None if args.device == "auto" else args.device)
    tokenizer, model = load_model_and_tokenizer(args.base_model, args.lora_dir, device, dtype, args.merge_lora)

    test_path = Path(args.test_jsonl)
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    fd_root = Path(args.fd_root)
    ensure_dir(out_root)

    items = []
    target_fps = set()
    with test_path.open() as f:
        for line in f:
            obj = json.loads(line)
            inp = obj["input"]
            fp = fingerprint(inp["domain_pddl"], inp["domain_nl"], inp["problem_nl"])
            items.append({**inp, "true_pddl": obj.get("output", ""), "fp": fp})
            target_fps.add(fp)

    meta = index_meta_for_test(data_root, args.diffs, target_fps)

    for idx, it in enumerate(items, 1):
        dom_name, diff, base = meta.get(it["fp"], (None, None, None))
        folder = out_root / f"{idx:06d}_{slugify(dom_name)}_d{diff if diff else 'xx'}_{base or it['fp'][:8]}"
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(it["domain_pddl"])
        (folder / "true_answer.pddl").write_text(it["true_pddl"])

        conv_log = (folder / "conversation.jsonl").open("w")
        last_problem = ""
        last_raw = ""
        durations = []
        final_status = "unknown"
        final_exit = 0

        for attempt in range(1, args.max_retries + 1):
            tdir = folder / f"try{attempt}"
            ensure_dir(tdir)
            if attempt == 1:
                user = build_user_initial(it["domain_pddl"], it["domain_nl"], it["problem_nl"])
            else:
                if final_status == "could_not_parse":
                    excerpt = (folder / f"try{attempt-1}" / "fd.log").read_text()[-1500:]
                    user = build_user_feedback_parse(it["domain_pddl"], it["problem_nl"], last_problem, excerpt)
                else:
                    user = build_user_feedback_unsolved(it["domain_pddl"], it["problem_nl"], last_problem, final_status, final_exit, durations[-1])

            prompt, raw, clean = greedy_generate(
                tokenizer, model, args.system_prompt, user,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget
            )
            (tdir / "problem.pddl").write_text(clean)
            (tdir / "raw_output.txt").write_text(raw)
            last_problem, last_raw = clean, raw

            status, rc, dt, _ = run_fd(fd_root, tdir, args.fd_timeout_s)
            durations.append(dt)
            final_status, final_exit = status, rc

            if status == "solution_found":
                break

        (folder / "final_output.pddl").write_text(last_problem)
        (folder / "final_full_output.txt").write_text(last_raw)
        (folder / "final_report.txt").write_text(
            f"status={final_status}\nexit_code={final_exit}\ndurations_s={','.join(f'{d:.1f}' for d in durations)}"
        )

    print(f"Done. Output -> {out_root}")


if __name__ == "__main__":
    main()
