#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import time
import hashlib
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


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
DOMAIN_NAME_RE = re.compile(r"\(domain\s+([^\s\)]+)", re.I)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--max_context_tokens", type=int, default=11000)
    p.add_argument("--total_token_budget", type=int, default=16384)
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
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
    h.update("\u241E".join([
        _normalize(domain_pddl),
        _normalize(domain_nl),
        _normalize(problem_nl)
    ]).encode("utf-8"))
    return h.hexdigest()


def slugify(text: Optional[str]) -> str:
    t = re.sub(r"\s+", "-", (text or "").strip())
    t = re.sub(r"[^A-Za-z0-9_\-]+", "", t)
    return t or "unknown"


def parse_domain_name(domain_pddl: str) -> str:
    m = DOMAIN_NAME_RE.search(domain_pddl)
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


def build_user_content(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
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


def load_model_and_tokenizer(base_dir: str, device: str, dtype: torch.dtype):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=device_map
    )
    if device == "cpu":
        model.to("cpu")

    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model


def greedy_generate(tokenizer, model, system_prompt: str, user_text: str,
                    max_ctx: int, max_new: int, budget: int) -> Tuple[str, str, str]:
    conv = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    prompt_text = tokenizer.apply_chat_template(
        conv, tokenize=False, add_generation_prompt=True
    )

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
            num_return_sequences=1,
            repetition_penalty=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    skip = model_inputs["input_ids"].shape[1]
    ans_ids = outputs[0, skip:]
    raw = tokenizer.decode(ans_ids, skip_special_tokens=True)
    clean = extract_pddl_only(raw)
    return prompt_text, raw, clean


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dev_choice = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(dev_choice)

    tokenizer, model = load_model_and_tokenizer(args.base_model, device, dtype)

    test_path = Path(args.test_jsonl).resolve()
    out_root = Path(args.out_root).resolve()
    ensure_dir(out_root)

    items: List[Dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            inp = obj.get("input", {}) or {}
            items.append({
                "domain_pddl": inp.get("domain_pddl", ""),
                "domain_nl": inp.get("domain_nl", ""),
                "problem_nl": inp.get("problem_nl", ""),
                "true_pddl": obj.get("output", ""),
                "meta_id": str(obj.get("meta", {}).get("id", "")),
            })

    start = time.time()
    for idx, it in enumerate(items, 1):
        dom_pddl = it["domain_pddl"]
        dom_nl = it["domain_nl"]
        prob_nl = it["problem_nl"]
        true_pddl = it["true_pddl"]
        meta_id = it["meta_id"]

        dom_name = parse_domain_name(dom_pddl)
        fp = fingerprint(dom_pddl, dom_nl, prob_nl)
        tail = hashlib.sha1(fp.encode("utf-8")).hexdigest()[:8]
        id_tag = f"id{meta_id}" if meta_id else "idxx"

        folder = out_root / f"{idx:06d}_{slugify(dom_name)}_{id_tag}_{tail}"
        ensure_dir(folder)

        user_text = build_user_content(dom_pddl, dom_nl, prob_nl)
        prompt, raw, clean = greedy_generate(
            tokenizer,
            model,
            args.system_prompt,
            user_text,
            args.max_context_tokens,
            args.max_new_tokens,
            args.total_token_budget
        )

        (folder / "domain.pddl").write_text(dom_pddl, encoding="utf-8")
        (folder / "true_answer.pddl").write_text(true_pddl, encoding="utf-8")
        (folder / "answer.pddl").write_text(clean, encoding="utf-8")
        (folder / "full_output.txt").write_text(raw, encoding="utf-8")
        (folder / "prompt_chatml.txt").write_text(prompt, encoding="utf-8")

    elapsed = time.time() - start
    print(f"Done. {len(items)}/{len(items)} samples processed in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
