#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model-based batch generation with Fast Downward feedback retry loop:
- Consistent chat mode (system+user, add_generation_prompt=True)
- Greedy decoding + dynamic token budget (input + output + EOS ≤ total_budget)
- Per-sample independent directory: {idx}_{domain}_d{diff}_{base or short hash}
- Interactive retry: try1/try2/... (each saves prompt/raw/problem/FD logs/plan*)
- Root directory contains: final_output.pddl / final_full_output.txt / conversation.jsonl / final_report.txt
- Support: with LoRA (--lora_dir points to adapter) / base model only (no --lora_dir)
"""

import argparse, json, re, time, hashlib, random, subprocess
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from peft import PeftModel
    _PEFT_AVAILABLE = True
except Exception:
    _PEFT_AVAILABLE = False

# ================== 默认提示（更利于 FD 成功） ==================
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

# ================== 解析参数 ==================
def parse_args():
    p = argparse.ArgumentParser(description="GPT-OSS (+LoRA optional) batch inference with Fast Downward feedback")
    p.add_argument("--test_jsonl", type=str, required=True, help="Test set JSONL path")
    p.add_argument("--data_root", type=str, required=True, help="Root directory for data")
    p.add_argument("--out_root", type=str, required=True, help="Output root directory (per-sample subdirs)")
    p.add_argument("--base_model", type=str, required=True, help="GPT-OSS base model path (e.g., GPT-OSS-20b)")
    p.add_argument("--lora_dir", type=str, default=None, help="LoRA weights directory; omit for base model only")
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--begin_idx", type=int, default=None, help="Start sample index (inclusive)")
    p.add_argument("--end_idx", type=int, default=None, help="End sample index (inclusive)")


    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_context_tokens", type=int, default=8192, help="Max input tokens (left truncation)")
    p.add_argument("--max_new_tokens",    type=int, default=8192,  help="Max generated tokens (will be tightened by total budget)")
    p.add_argument("--total_token_budget",type=int, default=13000, help="Total budget = input + output + EOS (aligned with training limit)")
    p.add_argument("--merge_lora", action="store_true", help="Merge LoRA after loading (faster inference + less GPU memory)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40], help="difficulty levels")

    # Fast Downward & retry
    p.add_argument("--fd_root", type=str, default="/path/to/downward", help="Fast Downward root directory (contains fast-downward.py)")
    p.add_argument("--fd_timeout_s", type=int, default=1800, help="Single FD timeout (seconds)")
    p.add_argument("--max_retries", type=int, default=5, help="Max retry attempts (including first)")
    return p.parse_args()

# ==================  Device and Precision Selection  ==================
def pick_device_and_dtype(force: Optional[str] = None) -> Tuple[str, torch.dtype]:
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32

# ================== Utility Functions ==================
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

FENCE_RE  = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)

def extract_pddl_only(text: str) -> str:
   
    if not t:
        return ""
    m = FENCE_RE.search(t)
    if m:
        t = m.group(1).strip()
    m2 = DEFINE_RE.search(t)
    if m2:
        s = t[m2.start():]
        depth, end_idx = 0, None
        for i, ch in enumerate(s):
            if ch == "(": depth += 1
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

def build_user_initial(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Domain NL:\n"
        f"{domain_nl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n"
        "\nInstruction:\n"
        "Output ONLY one valid PDDL problem starting with (define). No explanations."
    )

def build_user_feedback_parse(domain_pddl: str, problem_nl: str, last_problem_pddl: str, fd_excerpt: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL (failed to parse):\n"
        f"{last_problem_pddl}\n\n"
        "Planner feedback excerpt:\n"
        f"{fd_excerpt}\n\n"
        "Instruction:\n"
        "Fix syntax strictly and output ONLY one valid PDDL problem s-expression. No explanations."
    )

def build_user_feedback_unsolved(domain_pddl: str, problem_nl: str, last_problem_pddl: str,
                                 status: str, exit_code: int, duration_s: float) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n\n"
        "Previous problem PDDL (no plan):\n"
        f"{last_problem_pddl}\n\n"
        "Planner status:\n"
        f"{status} (exit_code={exit_code}, time={duration_s:.1f}s)\n\n"
        "Instruction:\n"
        "Revise minimally: ensure all objects/types exist, predicates match domain arity/types, "
        "add missing init facts/connectivity; then output ONLY one valid PDDL problem. No explanations."
    )


def clean_domain_name(dir_name: str) -> str:

    m = re.match(r"\d+_([a-zA-Z0-9\-]+)_d\d+_[a-f0-9]+", dir_name)
    if m:
        return m.group(1)   
    return dir_name  

def index_meta_for_test(data_root: Path, diffs: List[int], target_fps: Set[str]) -> Dict[str, Tuple[str, int, Optional[str]]]:
    meta: Dict[str, Tuple[str, int, Optional[str]]] = {}
    total_targets, found = len(target_fps), 0
    print(f"[{time.strftime('%X')}] Indexing metadata for test set (targets={total_targets}) …")

    for dom in data_root.iterdir():
        if not dom.is_dir() or not is_domain_dir(dom):
            continue
        dom_pddl = (dom / "domain.pddl").read_text(encoding="utf-8")
        dom_nl   = (dom / "domain_encoding.txt").read_text(encoding="utf-8")
        domain_name = clean_domain_name(dom.name)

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

# ================== load model ==================
def load_model_and_tokenizer(base_dir: str, lora_dir: Optional[str],
                             device: str, dtype: torch.dtype, merge: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    #tokenizer.padding_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=dtype, trust_remote_code=True, device_map=device_map,
        #attn_implementation="flash_attention_2",
    )

    if lora_dir:
        if not _PEFT_AVAILABLE:
            raise RuntimeError("peft not installed, but --lora_dir provided. Install peft or remove parameter.")
        model = PeftModel.from_pretrained(model, lora_dir)
        if merge:
            model = model.merge_and_unload()

    if device == "cpu":
        model.to("cpu")

    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model

# ================== generate (deterministic + budget protection) ==================
def greedy_generate_llama(tokenizer, model, system_prompt: str, user_text: str,
                          max_ctx: int, max_new: int, budget: int) -> Tuple[str, str, str]:
    """construct (system,user) conversation → (prompt_text, raw_output, cleaned_pddl)"""
    conv = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_text},
    ]
    prompt_text = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)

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

    gen_kwargs = dict(
        max_new_tokens=eff_new,
        do_sample=False, temperature=0.0, top_p=1.0,
        num_beams=1, num_return_sequences=1,
        repetition_penalty=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    t0 = time.time()
    with torch.inference_mode():
        outputs = model.generate(**model_inputs, **gen_kwargs)

    gen_time = time.time() - t0
    skip = model_inputs["input_ids"].shape[1]
    ans_ids = outputs[0, skip:]
    raw = tokenizer.decode(ans_ids, skip_special_tokens=True)
    clean = extract_pddl_only(raw)
    return prompt_text, raw, clean, gen_time

# ================== Fast Downward ==================
def run_fd(fd_root: Path, try_dir: Path, timeout_s: int) -> Tuple[str, int, float, Path]:
    """
    Use problem.pddl in try_dir with domain.pddl in parent directory.
    Returns: (status, exit_code, duration_s, log_path)
    """
    dom = try_dir.parent / "domain.pddl"
    prob = try_dir / "problem.pddl"
    log  = try_dir / "fd.log"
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


def main():
    args = parse_args()


    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(False)

    force = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(force)
    print(f"[{time.strftime('%X')}] Loading model on {device} (dtype={dtype}) …")
    tokenizer, model = load_model_and_tokenizer(args.base_model, args.lora_dir, device, dtype, args.merge_lora)
    print(f"[{time.strftime('%X')}] Model loaded.")

    test_path = Path(args.test_jsonl).resolve()
    data_root = Path(args.data_root).resolve()
    out_root  = Path(args.out_root).resolve()
    fd_root   = Path(args.fd_root).resolve()
    ensure_dir(out_root)

    metrics_path = out_root / "metrics.jsonl"
    metrics_f = metrics_path.open("w", encoding="utf-8")

    # test_dataset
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
            dom_nl   = _in.get("domain_nl", "")
            prob_nl  = _in.get("problem_nl", "")
            true_pddl= obj.get("output", "")

            fp = fingerprint(dom_pddl, dom_nl, prob_nl)
            items.append({
                "fp": fp,
                "domain_pddl": dom_pddl,
                "domain_nl": dom_nl,
                "problem_nl": prob_nl,
                "true_pddl": true_pddl,
            })
            target_fps.add(fp)

    print(f"[{time.strftime('%X')}] Loaded test set: {len(items)} item(s).")

    # （domain/diff/base）
    meta_map = index_meta_for_test(data_root, args.diffs, target_fps)


    start = time.time()
    n_total, n_done = len(items), 0

    for idx, it in enumerate(items, 1):
        if args.begin_idx is not None and idx < args.begin_idx:
            continue
        if args.end_idx is not None and idx > args.end_idx:
            break
        fp        = it["fp"]
        dom_pddl  = it["domain_pddl"]
        dom_nl    = it["domain_nl"]
        prob_nl   = it["problem_nl"]
        true_pddl = it["true_pddl"]

        domain_name, diff, base = meta_map.get(fp, (None, None, None))
        domain_slug = slugify(domain_name)
        diff_tag = f"d{diff:02d}" if isinstance(diff, int) else "d??"
        tail = base if base else hashlib.sha1(fp.encode("utf-8")).hexdigest()[:8]

        folder = out_root / f"{idx:06d}_{domain_slug}_{diff_tag}_{tail}"
        ensure_dir(folder)

        # fixed files
        (folder / "domain.pddl").write_text(dom_pddl, encoding="utf-8")
        (folder / "true_answer.pddl").write_text(true_pddl, encoding="utf-8")

        conv_path = folder / "conversation.jsonl"
        with conv_path.open("w", encoding="utf-8") as conv_log:
            # try1：
            try_id = 1
            tdir = folder / f"try{try_id}"
            ensure_dir(tdir)

            user0 = build_user_initial(dom_pddl, dom_nl, prob_nl)
            ptxt0, raw0, clean0, gen_t0= greedy_generate_llama(
                tokenizer, model, args.system_prompt, user0,
                args.max_context_tokens, args.max_new_tokens, args.total_token_budget
            )

            (tdir / "system_prompt.txt").write_text(args.system_prompt, encoding="utf-8")
            (tdir / "user_input.txt").write_text(user0, encoding="utf-8")
            (tdir / "prompt_chatml.txt").write_text(ptxt0, encoding="utf-8")
            (tdir / "raw_output.txt").write_text(raw0, encoding="utf-8")
            (tdir / "problem.pddl").write_text(clean0, encoding="utf-8")

            metrics_f.write(json.dumps({
                "sample_idx": idx,
                "round": try_id,
                "domain": domain_slug,
                "difficulty": diff,
                "stage": "generation",
                "llm_time_s": gen_t0,
            }) + "\n")
            metrics_f.flush()

            conv_log.write(json.dumps({
                "attempt": try_id,
                "stage": "generation",
                "domain": domain_slug,
                "difficulty": diff,
                "system": args.system_prompt,
                "user": user0,
                "prompt_len": len(ptxt0),
                "raw_len": len(raw0),
                "clean_len": len(clean0),
                "llm_time_s": gen_t0,
            }, ensure_ascii=False) + "\n")

            last_problem = clean0
            last_raw     = raw0
            durations: List[float] = []
            final_status, final_exit = "unknown", 0

            # feedback loop
            for attempt in range(1, args.max_retries + 1):
                cur_dir = folder / f"try{attempt}"
                ensure_dir(cur_dir)

                status, rc, dt, log_path = run_fd(fd_root, cur_dir, args.fd_timeout_s)
                durations.append(dt)

                conv_log.write(json.dumps({
                    "attempt": attempt,
                    "stage": "fd",
                    "fd_status": status,
                    "fd_exit_code": rc,
                    "fd_duration_s": dt,
                    "fd_log_path": str(log_path)
                }, ensure_ascii=False) + "\n")

                metrics_f.write(json.dumps({
                    "sample_idx": idx,
                    "domain": domain_slug,
                    "difficulty": diff,
                    "round": attempt,
                    "stage": "fd",
                    "fd_time_s": dt,
                    "fd_status": status,
                }) + "\n")
                metrics_f.flush()

                if status == "solution_found":
                    final_status, final_exit = status, rc
                    break

                if attempt >= args.max_retries:
                    final_status, final_exit = status, rc
                    break

                # Build feedback → generate next round (write to try{attempt+1})
                if status == "could_not_parse":
                    excerpt = (cur_dir / "fd.log").read_text(encoding="utf-8", errors="ignore")[-1500:]
                    userN = build_user_feedback_parse(dom_pddl, prob_nl, last_problem, excerpt)
                else:
                    userN = build_user_feedback_unsolved(dom_pddl, prob_nl, last_problem, status, rc, dt)

                next_id = attempt + 1
                ndir = folder / f"try{next_id}"
                ensure_dir(ndir)

                ptxtN, rawN, cleanN, gen_tN = greedy_generate_llama(
                    tokenizer, model, args.system_prompt, userN,
                    args.max_context_tokens, args.max_new_tokens, args.total_token_budget
                )

                (ndir / "system_prompt.txt").write_text(args.system_prompt, encoding="utf-8")
                (ndir / "user_input.txt").write_text(userN, encoding="utf-8")
                (ndir / "prompt_chatml.txt").write_text(ptxtN, encoding="utf-8")
                (ndir / "raw_output.txt").write_text(rawN, encoding="utf-8")
                (ndir / "problem.pddl").write_text(cleanN, encoding="utf-8")

                conv_log.write(json.dumps({
                    "attempt": next_id,
                    "stage": "generation_feedback",
                    "domain": domain_slug,
                    "difficulty": diff,
                    "system": args.system_prompt,
                    "user": userN,
                    "prompt_len": len(ptxtN),
                    "raw_len": len(rawN),
                    "clean_len": len(cleanN),
                    "llm_time_s": gen_tN,
                }, ensure_ascii=False) + "\n")

                metrics_f.write(json.dumps({
                    "sample_idx": idx,
                    "round": next_id,
                    "domain": domain_slug,
                    "difficulty": diff,
                    "stage": "generation",
                    "llm_time_s": gen_tN,
                }) + "\n")
                metrics_f.flush()

                last_problem = cleanN
                last_raw     = rawN

        # Keep final outputs in root directory
        (folder / "final_output.pddl").write_text(last_problem, encoding="utf-8")
        (folder / "final_full_output.txt").write_text(last_raw, encoding="utf-8")
        rep_lines = [
            f"status={final_status}",
            f"tries=up to {args.max_retries}",
            f"exit_code={final_exit}",
            "durations_s=" + ",".join(f"{d:.1f}" for d in durations),
            "",
            "Suggestion (if not solved):",
            "- Check :objects types and ensure all symbols used in :init/:goal are declared.",
            "- Ensure predicates in :init/:goal exist in the domain with correct arity.",
            "- Add missing connectivity/capacity/availability facts.",
            "- Try increasing planner time limit."
        ]
        (folder / "final_report.txt").write_text("\n".join(rep_lines), encoding="utf-8")

        n_done += 1
        if (n_done % 20 == 0) or (n_done == n_total):
            print(f"[{time.strftime('%X')}] processed {n_done}/{n_total}")

    dur = time.time() - start
    metrics_f.flush()
    metrics_f.close()
    print(f"Done. {n_done}/{n_total} samples processed. Output → {out_root} (elapsed {dur:.1f}s)")

if __name__ == "__main__":
    main()
