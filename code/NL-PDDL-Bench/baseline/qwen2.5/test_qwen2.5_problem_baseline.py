#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import time
import hashlib
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEFAULT_SYSTEM_PROMPT = (
    "You are a PDDL planning expert. "
    "Given the domain definition and a natural-language problem description, "
    "write the correct PDDL problem file."
)

FENCE_RE = re.compile(r"```(?:pddl|lisp|scheme|text)?\s*(.*?)```", re.S | re.I)
DEFINE_RE = re.compile(r"\(define\b", re.I)


def parse_args():
    p = argparse.ArgumentParser(
        description="Batch inference for PDDL generation on Qwen2.5-7B-Instruct (base, no LoRA)"
    )
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_context_tokens", type=int, default=15000)
    p.add_argument("--total_token_budget", type=int, default=16384)

    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    p.add_argument("--diffs", type=int, nargs="+", default=[10, 20, 30, 40])
    return p.parse_args()


def pick_device_and_dtype(force: Optional[str]) -> Tuple[str, torch.dtype]:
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


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def is_domain_dir(d: Path) -> bool:
    return (d / "domain.pddl").is_file() and (d / "domain_encoding.txt").is_file()


def build_chatml_prompt(instruction: str, input_obj: Any) -> str:
    user_text = str(input_obj)
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def load_model_and_tokenizer(base_dir: str, device: str, dtype: torch.dtype):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.truncation_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=dtype, trust_remote_code=True, device_map=device_map
    )
    if device == "cpu":
        model.to("cpu")

    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model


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


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(False)

    dev = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(dev)
    print(f"[{time.strftime('%X')}] Loading base model on {device} (dtype={dtype}) …")
    tokenizer, model = load_model_and_tokenizer(args.base_model, device, dtype)
    print(f"[{time.strftime('%X')}] Model loaded.")

    test_path = Path(args.test_jsonl).resolve()
    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    ensure_dir(out_root)

    items: List[Dict[str, Any]] = []
    target_fps: Set[str] = set()

    with test_path.open("r", encoding="utf-8") as fin:
        for ln, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] bad JSON line #{ln}, skipped.")
                continue

            instruction = obj.get("instruction", DEFAULT_SYSTEM_PROMPT) or DEFAULT_SYSTEM_PROMPT
            _in: Dict[str, Any] = obj.get("input", {})

            dom_pddl = _in.get("domain_pddl", "")
            dom_nl = _in.get("domain_nl", "")
            prob_nl = _in.get("problem_nl", "")
            true_pddl = obj.get("output", "")

            fp = fingerprint(dom_pddl, dom_nl, prob_nl)
            items.append(
                {
                    "fp": fp,
                    "instruction": instruction,
                    "input_obj": _in,
                    "domain_pddl": dom_pddl,
                    "domain_nl": dom_nl,
                    "problem_nl": prob_nl,
                    "true_pddl": true_pddl,
                }
            )
            target_fps.add(fp)

    print(f"[{time.strftime('%X')}] Loaded test set: {len(items)} item(s).")

    meta_map = index_meta_for_test(data_root, args.diffs, target_fps)

    start = time.time()
    n_total = len(items)
    n_ok = 0

    for idx, it in enumerate(items, 1):
        instruction = it["instruction"]
        input_obj = it["input_obj"]
        dom_pddl = it["domain_pddl"]
        true_pddl = it["true_pddl"]
        fp = it["fp"]

        domain_name, diff, base = meta_map.get(fp, (None, None, None))
        domain_slug = slugify(domain_name)
        diff_tag = f"d{diff:02d}" if isinstance(diff, int) else "d??"
        tail = base if base else hashlib.sha1(fp.encode("utf-8")).hexdigest()[:8]

        prompt_text = build_chatml_prompt(instruction, input_obj)

        model_inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=args.max_context_tokens,
        )
        model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

        input_len = model_inputs["input_ids"].shape[1]
        allowed_new = max(1, args.total_token_budget - input_len - 1)
        effective_max_new = min(args.max_new_tokens, allowed_new)
        if effective_max_new < args.max_new_tokens:
            print(
                f"[INFO] sample {idx}: input_len={input_len}, "
                f"clip max_new_tokens {args.max_new_tokens} -> {effective_max_new} "
                f"to fit budget {args.total_token_budget}"
            )

        gen_kwargs = dict(
            max_new_tokens=effective_max_new,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
            num_return_sequences=1,
            repetition_penalty=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        with torch.inference_mode():
            outputs = model.generate(**model_inputs, **gen_kwargs)

        skip = model_inputs["input_ids"].shape[1]
        answer_ids = outputs[0, skip:]
        full_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
        cleaned_pddl = extract_pddl_only(full_text)

        folder = out_root / f"{idx:06d}_{domain_slug}_{diff_tag}_{tail}"
        ensure_dir(folder)
        (folder / "domain.pddl").write_text(dom_pddl, encoding="utf-8")
        (folder / "true_answer.pddl").write_text(true_pddl, encoding="utf-8")
        (folder / "answer.pddl").write_text(cleaned_pddl, encoding="utf-8")
        (folder / "full_output.txt").write_text(full_text, encoding="utf-8")

        n_ok += 1
        if n_ok % 50 == 0 or n_ok == n_total:
            print(f"[{time.strftime('%X')}] processed {n_ok}/{n_total}")

    dur = time.time() - start
    print(f"Done. {n_ok}/{n_total} samples processed. Output → {out_root} (elapsed {dur:.1f}s)")


if __name__ == "__main__":
    main()
