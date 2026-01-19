#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    p = argparse.ArgumentParser(
        description="Batch inference for PDDL generation with optional LoRA and Fast Downward feedback."
    )
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--lora_dir", type=str, default=None)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)

    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max_context_tokens", type=int, default=4096)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--total_token_budget", type=int, default=4096)
    p.add_argument("--merge_lora", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])

    p.add_argument("--fd_root", type=str, required=True)
    p.add_argument("--fd_timeout_s", type=int, default=1800)
    p.add_argument("--max_retries", type=int, default=5)
    p.add_argument("--fd_alias", type=str, default="lama-first")
    return p.parse_args()


def pick_device_and_dtype(force: Optional[str] = None) -> Tuple[str, torch.dtype]:
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dt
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
        s = t[m2.start() :]
        depth = 0
        end_idx: Optional[int] = None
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


def build_user_feedback_parse(domain_pddl: str, problem_nl: str, last_problem_pddl: str, fd_excerpt: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_problem_pddl}\n\n"
        "Planner feedback excerpt:\n"
        f"{fd_excerpt}\n\n"
        "Instruction:\n"
        "Fix syntax strictly and output ONLY one valid PDDL problem s-expression. No explanations."
    )


def build_user_feedback_unsolved(
    domain_pddl: str, problem_nl: str, last_problem_pddl: str, status: str, exit_code: int, duration_s: float
) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL:\n"
        f"{last_problem_pddl}\n\n"
        "Planner status:\n"
        f"{status} exit_code={exit_code} time={duration_s:.1f}s\n\n"
        "Instruction:\n"
        "Revise minimally to make the problem solvable and output ONLY one valid PDDL problem. No explanations."
    )


def index_meta_for_test(
    data_root: Path, diffs: List[int], target_fps: Set[str]
) -> Dict[str, Tuple[str, int, Optional[str]]]:
    meta: Dict[str, Tuple[str, int, Optional[str]]] = {}
    total_targets = len(target_fps)
    found = 0
    print(f"[{time.strftime('%X')}] Indexing metadata for test set (targets={total_targets}) ...")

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
                        print(f"  matched {found}/{total_targets} ...")
                    if found >= total_targets:
                        return meta

    print(f"  matched {found}/{total_targets}.")
    return meta


def load_model_and_tokenizer(
    base_dir: str, lora_dir: Optional[str], device: str, dtype: torch.dtype, merge: bool
):
    tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.truncation_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=dtype, trust_remote_code=True, device_map=device_map
    )

    if lora_dir:
        if not _PEFT_AVAILABLE:
            raise RuntimeError("peft is required when --lora_dir is provided.")
        model = PeftModel.from_pretrained(model, lora_dir)
        if merge:
            model = model.merge_and_unload()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id

    if device == "cpu":
        model.to("cpu")
    model.eval()
    return tok, model


def greedy_generate(
    tok, model, system_prompt: str, user_text: str, max_ctx: int, max_new: int, budget: int
) -> Tuple[str, str, str]:
    conv = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
    prompt_text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)

    model_inputs = tok(
        prompt_text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_ctx
    )
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    input_len = model_inputs["input_ids"].shape[1]
    allowed_new = max(1, budget - input_len - 1)
    eff_new = max(1, min(max_new, allowed_new))

    gen_kwargs = dict(
        max_new_tokens=eff_new,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        num_beams=1,
        num_return_sequences=1,
        repetition_penalty=1.0,
        use_cache=False,
    )
    with torch.inference_mode():
        outputs = model.generate(**model_inputs, **gen_kwargs)

    skip = model_inputs["input_ids"].shape[1]
    ans_ids = outputs[0, skip:]
    raw = tok.decode(ans_ids, skip_special_tokens=True)
    clean = extract_pddl_only(raw)
    return prompt_text, raw, clean


def run_fd(fd_root: Path, domain_path: Path, problem_path: Path, work_dir: Path, timeout_s: int, alias: str):
    log = work_dir / "fd.log"
    plan_prefix = work_dir / "plan"

    t0 = time.time()
    cmd = [
        str(fd_root / "fast-downward.py"),
        "--alias",
        alias,
        "--plan-file",
        str(plan_prefix),
        str(domain_path),
        str(problem_path),
    ]

    with log.open("w", encoding="utf-8") as fout:
        try:
            p = subprocess.run(cmd, stdout=fout, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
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
        plans = list(work_dir.glob(f"{plan_prefix.name}*"))
        status = "solution_found" if len(plans) > 0 else "unsolved"
    elif rc != 0:
        status = "error"
    else:
        status = "unsolved"

    return status, rc, dt, log


def load_test_items(test_path: Path) -> Tuple[List[Dict[str, Any]], Set[str]]:
    items: List[Dict[str, Any]] = []
    fps: Set[str] = set()

    with test_path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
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
            fps.add(fp)

    return items, fps


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(False)

    force = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(force)

    print(f"[{time.strftime('%X')}] Loading model on {device} (dtype={dtype}) ...")
    tok, model = load_model_and_tokenizer(args.base_model, args.lora_dir, device, dtype, args.merge_lora)
    print(f"[{time.strftime('%X')}] Model loaded.")

    test_path = Path(args.test_jsonl).resolve()
    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    fd_root = Path(args.fd_root).resolve()
    ensure_dir(out_root)

    items, target_fps = load_test_items(test_path)
    print(f"[{time.strftime('%X')}] Loaded test set: {len(items)} item(s).")

    meta_map = index_meta_for_test(data_root, args.diffs, target_fps)

    start = time.time()
    n_total = len(items)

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

        sample_dir = out_root / f"{idx:06d}_{domain_slug}_{diff_tag}_{tail}"
        ensure_dir(sample_dir)

        domain_path = sample_dir / "domain.pddl"
        (sample_dir / "true_answer.pddl").write_text(true_pddl, encoding="utf-8")
        domain_path.write_text(dom_pddl, encoding="utf-8")

        conv_path = sample_dir / "conversation.jsonl"
        last_problem = ""
        last_raw = ""
        durations: List[float] = []
        final_status = "unknown"
        final_exit = 0
        tries_used = 0

        user0 = build_user_initial(dom_pddl, dom_nl, prob_nl)
        ptxt0, raw0, clean0 = greedy_generate(
            tok, model, args.system_prompt, user0, args.max_context_tokens, args.max_new_tokens, args.total_token_budget
        )

        tdir1 = sample_dir / "try1"
        ensure_dir(tdir1)
        (tdir1 / "system_prompt.txt").write_text(args.system_prompt, encoding="utf-8")
        (tdir1 / "user_input.txt").write_text(user0, encoding="utf-8")
        (tdir1 / "prompt_chatml.txt").write_text(ptxt0, encoding="utf-8")
        (tdir1 / "raw_output.txt").write_text(raw0, encoding="utf-8")
        (tdir1 / "problem.pddl").write_text(clean0, encoding="utf-8")

        last_problem = clean0
        last_raw = raw0

        with conv_path.open("w", encoding="utf-8") as conv_log:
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

            for attempt in range(1, args.max_retries + 1):
                tries_used = attempt
                cur_dir = sample_dir / f"try{attempt}"
                ensure_dir(cur_dir)

                problem_path = cur_dir / "problem.pddl"
                if attempt == 1:
                    problem_path.write_text(clean0, encoding="utf-8")
                else:
                    problem_path.write_text(last_problem, encoding="utf-8")

                status, rc, dt, log_path = run_fd(
                    fd_root, domain_path, problem_path, cur_dir, args.fd_timeout_s, args.fd_alias
                )
                durations.append(dt)

                conv_log.write(
                    json.dumps(
                        {
                            "attempt": attempt,
                            "stage": "fd",
                            "fd_status": status,
                            "fd_exit_code": rc,
                            "fd_duration_s": dt,
                            "fd_log_path": str(log_path),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                if status == "solution_found":
                    final_status, final_exit = status, rc
                    break

                if attempt >= args.max_retries:
                    final_status, final_exit = status, rc
                    break

                if status == "could_not_parse":
                    excerpt = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
                    userN = build_user_feedback_parse(dom_pddl, prob_nl, last_problem, excerpt)
                else:
                    userN = build_user_feedback_unsolved(dom_pddl, prob_nl, last_problem, status, rc, dt)

                next_id = attempt + 1
                next_dir = sample_dir / f"try{next_id}"
                ensure_dir(next_dir)

                ptxtN, rawN, cleanN = greedy_generate(
                    tok,
                    model,
                    args.system_prompt,
                    userN,
                    args.max_context_tokens,
                    args.max_new_tokens,
                    args.total_token_budget,
                )

                (next_dir / "system_prompt.txt").write_text(args.system_prompt, encoding="utf-8")
                (next_dir / "user_input.txt").write_text(userN, encoding="utf-8")
                (next_dir / "prompt_chatml.txt").write_text(ptxtN, encoding="utf-8")
                (next_dir / "raw_output.txt").write_text(rawN, encoding="utf-8")
                (next_dir / "problem.pddl").write_text(cleanN, encoding="utf-8")

                conv_log.write(
                    json.dumps(
                        {
                            "attempt": next_id,
                            "stage": "generation_feedback",
                            "system": args.system_prompt,
                            "user": userN,
                            "prompt_len": len(ptxtN),
                            "raw_len": len(rawN),
                            "clean_len": len(cleanN),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                last_problem = cleanN
                last_raw = rawN

        (sample_dir / "final_output.pddl").write_text(last_problem, encoding="utf-8")
        (sample_dir / "final_full_output.txt").write_text(last_raw, encoding="utf-8")

        rep_lines = [
            f"status={final_status}",
            f"tries={tries_used}",
            f"exit_code={final_exit}",
            "durations_s=" + ",".join(f"{d:.1f}" for d in durations),
        ]
        (sample_dir / "final_report.txt").write_text("\n".join(rep_lines), encoding="utf-8")

        if idx % 20 == 0 or idx == n_total:
            print(f"[{time.strftime('%X')}] processed {idx}/{n_total}")

    dur = time.time() - start
    print(f"Done. {n_total}/{n_total} samples processed. Output -> {out_root} (elapsed {dur:.1f}s)")


if __name__ == "__main__":
    main()
