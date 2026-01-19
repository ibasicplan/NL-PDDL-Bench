#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Baseline inference with a deterministic planner check")
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)

    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)

    p.add_argument("--max_context_tokens", type=int, default=12000)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--total_token_budget", type=int, default=16384)

    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=123)

    p.add_argument("--fd_root", type=str, required=True)
    p.add_argument("--fd_timeout_s", type=int, default=1800)

    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])
    return p.parse_args()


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
        s = t[m2.start() :]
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


def ensure_dir(p: Path) -> None:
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
        "Output ONLY one valid PDDL problem starting with (define). No explanations."
    )


def index_meta_for_test(
    data_root: Path, diffs: List[int], target_fps: Set[str]
) -> Dict[str, Tuple[str, int, Optional[str]]]:
    meta: Dict[str, Tuple[str, int, Optional[str]]] = {}
    total_targets = len(target_fps)
    found = 0
    print(f"[{time.strftime('%X')}] Indexing metadata for test set (targets={total_targets}) …")

    for dom in data_root.iterdir():
        if not dom.is_dir() or not is_domain_dir(dom):
            continue
        dom_pddl = (dom / "domain.pddl").read_text(encoding="utf-8")
        dom_nl = (dom / "domain_encoding.txt").read_text(encoding="utf-8")
        domain_name = dom.name

        for d in diffs:
            fd = dom / f"problem{d}_fd"
            if not fd.is_dir():
                continue
            for nl in fd.glob("p*_nl.txt"):
                base = nl.stem.replace("_nl", "")
                prob_nl = nl.read_text(encoding="utf-8")
                fp = fingerprint(dom_pddl, dom_nl, prob_nl)
                if fp in target_fps and fp not in meta:
                    meta[fp] = (domain_name, d, base)
                    found += 1
                    if found % 50 == 0:
                        print(f"  matched {found}/{total_targets} …")
                    if found >= total_targets:
                        print(f"  matched all {total_targets}, stop indexing.")
                        return meta

    print(f"  matched {found}/{total_targets}.")
    return meta


def pick_device_and_dtype(force: Optional[str] = None) -> Tuple[str, torch.dtype]:
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


def load_model_and_tokenizer(base_dir: str, device: str, dtype: torch.dtype):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=dtype, trust_remote_code=True, device_map=device_map
    )
    model.config.use_cache = True
    if device == "cpu":
        model.to("cpu")
    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model


@torch.no_grad()
def greedy_generate(
    tokenizer,
    model,
    system_prompt: str,
    user_text: str,
    max_ctx: int,
    max_new: int,
    budget: int,
) -> Tuple[str, str, str]:
    conv = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    prompt_text = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_ctx,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    input_len = inputs["input_ids"].shape[1]
    allowed_new = max(1, budget - input_len - 1)
    eff_new = min(max_new, allowed_new)

    outputs = model.generate(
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

    ans_ids = outputs[0, input_len:]
    raw = tokenizer.decode(ans_ids, skip_special_tokens=True)
    clean = extract_pddl_only(raw)
    return prompt_text, raw, clean


def run_fd(fd_root: Path, try_dir: Path, timeout_s: int) -> Tuple[str, int, float, Path]:
    dom = try_dir / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log = try_dir / "fd.log"
    plan_prefix = try_dir / "plan"

    t0 = time.time()
    cmd = [
        str(fd_root / "fast-downward.py"),
        "--alias",
        "lama-first",
        "--plan-file",
        str(plan_prefix),
        str(dom),
        str(prob),
    ]

    with log.open("w", encoding="utf-8") as fout:
        try:
            p = subprocess.run(
                cmd, stdout=fout, stderr=subprocess.STDOUT, timeout=timeout_s, check=False
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            fout.write(f"\n[TIMEOUT] Reached {timeout_s} seconds.\n")
            rc = 124

    dt = time.time() - t0
    text = log.read_text(encoding="utf-8", errors="ignore")

    if rc == 124:
        status = "timeout"
    elif re.search(r"Could not parse task file|Missing '\)'|Syntax error", text, re.I):
        status = "could_not_parse"
    elif re.search(r"Solution found\.", text):
        plans = list(try_dir.glob(f"{plan_prefix.name}*"))
        status = "solution_found" if len(plans) > 0 else "unsolved"
    elif rc != 0:
        status = "error"
    else:
        status = "unsolved"

    return status, rc, dt, log


def set_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()

    set_seeds(args.seed)
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    force = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(force)

    print(f"[{time.strftime('%X')}] Loading model on {device} (dtype={dtype}) …")
    tokenizer, model = load_model_and_tokenizer(args.base_model, device, dtype)
    print(f"[{time.strftime('%X')}] Model loaded.")

    test_path = Path(args.test_jsonl).resolve()
    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    fd_root = Path(args.fd_root).resolve()
    ensure_dir(out_root)

    items: List[Dict[str, Any]] = []
    target_fps: Set[str] = set()

    with test_path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] bad JSON line #{line_no}, skipped.")
                continue

            _in: Dict[str, Any] = obj.get("input", {})
            dom_pddl = _in.get("domain_pddl", "")
            dom_nl = _in.get("domain_nl", "")
            prob_nl = _in.get("problem_nl", "")
            true_pddl = obj.get("output", "")

            fp = fingerprint(dom_pddl, dom_nl, prob_nl)
            items.append(
                {
                    "fp": fp,
                    "domain_pddl": dom_pddl,
                    "domain_nl": dom_nl,
                    "problem_nl": prob_nl,
                    "true_pddl": true_pddl,
                }
            )
            target_fps.add(fp)

    print(f"[{time.strftime('%X')}] Loaded test set: {len(items)} item(s).")

    meta_map = index_meta_for_test(data_root, args.diffs, target_fps)

    n_total = len(items)
    n_success = 0
    n_parse_fail = 0
    n_timeout = 0
    n_error = 0
    n_unsolved = 0

    t_start = time.time()

    for idx, it in enumerate(items, 1):
        fp = it["fp"]
        dom_pddl = it["domain_pddl"]
        dom_nl = it["domain_nl"]
        prob_nl = it["problem_nl"]
        true_pddl = it["true_pddl"]

        domain_name, diff, base = meta_map.get(fp, (None, None, None))
        domain_slug = slugify(domain_name)
        diff_tag = f"d{diff:02d}" if isinstance(diff, int) else "d??"
        tail = base if base else hashlib.sha1(fp.encode("utf-8")).hexdigest()[:8]

        folder = out_root / f"{idx:06d}_{domain_slug}_{diff_tag}_{tail}"
        ensure_dir(folder)

        (folder / "domain.pddl").write_text(dom_pddl, encoding="utf-8")
        (folder / "true_answer.pddl").write_text(true_pddl, encoding="utf-8")

        user0 = build_user_initial(dom_pddl, dom_nl, prob_nl)
        ptxt0, raw0, clean0 = greedy_generate(
            tokenizer,
            model,
            args.system_prompt,
            user0,
            args.max_context_tokens,
            args.max_new_tokens,
            args.total_token_budget,
        )

        (folder / "system_prompt.txt").write_text(args.system_prompt, encoding="utf-8")
        (folder / "user_input.txt").write_text(user0, encoding="utf-8")
        (folder / "prompt_chatml.txt").write_text(ptxt0, encoding="utf-8")
        (folder / "raw_output.txt").write_text(raw0, encoding="utf-8")
        (folder / "problem.pddl").write_text(clean0, encoding="utf-8")

        status, rc, dt, log_path = run_fd(fd_root, folder, args.fd_timeout_s)

        with (folder / "conversation.jsonl").open("w", encoding="utf-8") as conv_log:
            conv_log.write(
                json.dumps(
                    {
                        "attempt": 1,
                        "stage": "generation",
                        "system": args.system_prompt,
                        "user": user0,
                        "prompt_len": len(ptxt0),
                        "raw_len": len(raw0),
                        "clean_len": len(clean0),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            conv_log.write(
                json.dumps(
                    {
                        "attempt": 1,
                        "stage": "fd",
                        "fd_status": status,
                        "fd_exit_code": rc,
                        "fd_duration_s": dt,
                        "fd_log_path": str(log_path.name),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        (folder / "final_output.pddl").write_text(clean0, encoding="utf-8")
        (folder / "final_full_output.txt").write_text(raw0, encoding="utf-8")
        (folder / "final_report.txt").write_text(
            "\n".join(
                [
                    f"status={status}",
                    "tries=1",
                    f"exit_code={rc}",
                    f"duration_s={dt:.1f}",
                ]
            ),
            encoding="utf-8",
        )

        if status == "solution_found":
            n_success += 1
        elif status == "could_not_parse":
            n_parse_fail += 1
        elif status == "timeout":
            n_timeout += 1
        elif status == "error":
            n_error += 1
        else:
            n_unsolved += 1

        if (idx % 20 == 0) or (idx == n_total):
            print(f"[{time.strftime('%X')}] processed {idx}/{n_total} …")

    dur = time.time() - t_start

    def pct(x: int) -> float:
        return 100.0 * x / max(1, n_total)

    summary = {
        "total": n_total,
        "success": n_success,
        "success_rate_%": f"{pct(n_success):.2f}",
        "could_not_parse": n_parse_fail,
        "could_not_parse_rate_%": f"{pct(n_parse_fail):.2f}",
        "timeout": n_timeout,
        "timeout_rate_%": f"{pct(n_timeout):.2f}",
        "error": n_error,
        "error_rate_%": f"{pct(n_error):.2f}",
        "unsolved": n_unsolved,
        "unsolved_rate_%": f"{pct(n_unsolved):.2f}",
        "elapsed_s": round(dur, 1),
    }

    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n==== SUMMARY ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Output -> {out_root}")
    print("Done.")


if __name__ == "__main__":
    main()
