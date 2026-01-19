#!/usr/bin/env python3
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
from peft import PeftModel


FENCE_RE = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)

SYSTEM_PROMPT_BASE = (
    "You are a PDDL planning expert. "
    "Given the domain definition and a natural-language problem description, "
    "write a correct PDDL problem file.\n"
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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_context_tokens", type=int, default=15000)
    p.add_argument("--total_token_budget", type=int, default=16384)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])
    p.add_argument("--fd_root", type=str, required=True)
    p.add_argument("--fd_timeout_s", type=int, default=1800)
    p.add_argument("--max_retries", type=int, default=5)
    return p.parse_args()


def pick_device_and_dtype(force: Optional[str]):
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
    payload = "\u241E".join([_normalize(domain_pddl), _normalize(domain_nl), _normalize(problem_nl)])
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
        end_idx = None
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        if end_idx is not None:
            return s[:end_idx].strip()
        last = s.rfind(")")
        if last != -1:
            return s[: last + 1].strip()
    return t


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def is_domain_dir(d: Path) -> bool:
    return (d / "domain.pddl").is_file() and (d / "domain_encoding.txt").is_file()


def build_chatml_prompt(instruction: str, input_obj: Any) -> str:
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{str(input_obj)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def load_model_and_tokenizer(base_dir: str, lora_dir: str, device: str, dtype: torch.dtype, merge: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.truncation_side = "left"
    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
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
    return tokenizer, model


def greedy_generate(tokenizer, model, instruction: str, input_obj: Dict[str, Any],
                    max_ctx: int, max_new: int, budget: int) -> Tuple[str, str, str]:
    prompt_text = build_chatml_prompt(instruction, input_obj)
    model_inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_ctx
    )
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}
    input_len = model_inputs["input_ids"].shape[1]
    allowed_new = max(1, budget - input_len - 1)
    eff_new = min(max_new, allowed_new)
    with torch.inference_mode():
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=eff_new,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    ans_ids = outputs[0, input_len:]
    raw = tokenizer.decode(ans_ids, skip_special_tokens=True)
    clean = extract_pddl_only(raw)
    return prompt_text, raw, clean


def run_fd(fd_root: Path, try_dir: Path, timeout_s: int) -> Tuple[str, int, float, Path]:
    dom = try_dir.parent / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log = try_dir / "fd.log"
    plan_prefix = try_dir / "plan"
    t0 = time.time()
    cmd = [
        str(fd_root / "fast-downward.py"),
        "--alias", "lama-first",
        "--plan-file", str(plan_prefix),
        str(dom), str(prob)
    ]
    with log.open("w", encoding="utf-8") as fout:
        try:
            p = subprocess.run(cmd, stdout=fout, stderr=subprocess.STDOUT,
                               timeout=timeout_s, check=False)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            fout.write("\n[TIMEOUT]\n")
            rc = 124
    dt = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="ignore")
    if rc == 124:
        status = "timeout"
    elif re.search(r"Could not parse task file|Missing '\)'|Syntax error", text, re.I):
        status = "could_not_parse"
    elif re.search(r"Solution found\.", text):
        plans = list(try_dir.glob(f"{plan_prefix.name}*"))
        status = "solution_found" if plans else "unsolved"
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

    dev = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(dev)
    tokenizer, model = load_model_and_tokenizer(
        args.base_model, args.lora_dir, device, dtype, args.merge_lora
    )

    test_path = Path(args.test_jsonl)
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    fd_root = Path(args.fd_root)
    ensure_dir(out_root)

    items = []
    target_fps = set()
    with test_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            obj = json.loads(line)
            instruction = obj.get("instruction", SYSTEM_PROMPT_BASE) or SYSTEM_PROMPT_BASE
            _in = obj.get("input", {})
            dom_pddl = _in.get("domain_pddl", "")
            dom_nl = _in.get("domain_nl", "")
            prob_nl = _in.get("problem_nl", "")
            true_pddl = obj.get("output", "")
            fp = fingerprint(dom_pddl, dom_nl, prob_nl)
            items.append((fp, instruction, _in, dom_pddl, dom_nl, prob_nl, true_pddl))
            target_fps.add(fp)

    meta = {}
    for dom in data_root.iterdir():
        if not is_domain_dir(dom):
            continue
        dom_pddl = (dom / "domain.pddl").read_text(encoding="utf-8")
        dom_nl = (dom / "domain_encoding.txt").read_text(encoding="utf-8")
        for d in args.diffs:
            fd = dom / f"problem{d}_fd"
            if not fd.is_dir():
                continue
            for nl in fd.glob("p*_nl.txt"):
                prob_nl = nl.read_text(encoding="utf-8")
                fp = fingerprint(dom_pddl, dom_nl, prob_nl)
                if fp in target_fps:
                    meta[fp] = (dom.name, d, nl.stem.replace("_nl", ""))

    for idx, (fp, instruction, _in, dom_pddl, dom_nl, prob_nl, true_pddl) in enumerate(items, 1):
        domain_name, diff, base = meta.get(fp, (None, None, None))
        folder = out_root / f"{idx:06d}_{slugify(domain_name)}_d{diff:02d}_{base or fp[:8]}"
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(dom_pddl)
        (folder / "true_answer.pddl").write_text(true_pddl)

        last_problem = ""
        last_raw = ""
        durations = []
        final_status = "unknown"
        final_exit = 0

        conv_log = (folder / "conversation.jsonl").open("w", encoding="utf-8")
        try:
            inp = {"domain_pddl": dom_pddl, "domain_nl": dom_nl, "problem_nl": prob_nl}
            prompt, raw, clean = greedy_generate(
                tokenizer, model, instruction, inp,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget
            )
            try_dir = folder / "try1"
            ensure_dir(try_dir)
            (try_dir / "problem.pddl").write_text(clean)
            conv_log.write(json.dumps({"attempt": 1, "stage": "generation"}) + "\n")
            last_problem, last_raw = clean, raw

            for attempt in range(1, args.max_retries + 1):
                status, rc, dt, _ = run_fd(fd_root, try_dir, args.fd_timeout_s)
                durations.append(dt)
                if status == "solution_found" or attempt == args.max_retries:
                    final_status, final_exit = status, rc
                    break
                inp = {"domain_pddl": dom_pddl, "problem_nl": prob_nl, "last_problem_pddl": last_problem}
                prompt, raw, clean = greedy_generate(
                    tokenizer, model, instruction, inp,
                    args.max_context_tokens, args.max_new_tokens, args.total_token_budget
                )
                try_dir = folder / f"try{attempt+1}"
                ensure_dir(try_dir)
                (try_dir / "problem.pddl").write_text(clean)
                last_problem, last_raw = clean, raw
        finally:
            conv_log.close()

        (folder / "final_output.pddl").write_text(last_problem)
        (folder / "final_full_output.txt").write_text(last_raw)
        (folder / "final_report.txt").write_text(
            f"status={final_status}\nexit_code={final_exit}\n"
            + "durations_s=" + ",".join(f"{d:.1f}" for d in durations)
        )


if __name__ == "__main__":
    main()
