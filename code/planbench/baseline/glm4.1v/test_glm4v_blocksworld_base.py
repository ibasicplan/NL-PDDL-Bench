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
from transformers import AutoTokenizer, AutoProcessor
from transformers import Glm4vForConditionalGeneration


DEFAULT_SYSTEM_PROMPT = (
    "You are a PDDL planning expert. "
    "Given the domain definition and a natural-language problem description, "
    "write the correct PDDL problem file."
)


def parse_args():
    p = argparse.ArgumentParser(description="Blocksworld JSONL inference with a base multimodal model.")
    p.add_argument("--test_jsonl", type=str, required=True)
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--use_instruction_as_system", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_context_tokens", type=int, default=11000)
    p.add_argument("--total_token_budget", type=int, default=12288)
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    return p.parse_args()


def pick_device_and_dtype(force: Optional[str] = None) -> Tuple[str, torch.dtype]:
    if force == "cpu":
        return "cpu", torch.float32
    if torch.cuda.is_available() and force != "cpu":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


def normalize_eol(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")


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


def slugify(text: Optional[str]) -> str:
    t = re.sub(r"\s+", "-", (text or "unknown").strip())
    t = re.sub(r"[^A-Za-z0-9_\-]+", "", t)
    return t or "unknown"


def parse_domain_name(domain_pddl: str) -> str:
    m = re.search(r"\(define\s*\(\s*domain\s+([^) \t\r\n]+)\)", domain_pddl, re.I)
    return m.group(1) if m else "unknown"


def build_user_content(domain_pddl: str, domain_nl: str, problem_nl: str) -> str:
    return (
        "Domain PDDL:\n"
        f"{domain_pddl}\n\n"
        "Domain NL:\n"
        f"{domain_nl}\n\n"
        "Problem (natural language):\n"
        f"{problem_nl}\n"
    )


def build_messages(system_prompt: str, user_text: str):
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]


def render_prompt(tokenizer, processor, system_prompt: str, user_text: str) -> str:
    msgs = build_messages(system_prompt, user_text)
    if processor is not None and hasattr(processor, "apply_chat_template"):
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return (
        "[gMASK]<sop><|system|>\n"
        + system_prompt
        + "<|user|>\n"
        + user_text
        + "<|assistant|>\n"
    )


def load_model_and_tokproc(base_dir: str, device: str, dtype: torch.dtype):
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)

    try:
        processor = AutoProcessor.from_pretrained(base_dir, trust_remote_code=True, use_fast=True)
    except Exception:
        try:
            processor = AutoProcessor.from_pretrained(base_dir, trust_remote_code=True, use_fast=False)
        except Exception:
            processor = None

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    device_map = "auto" if device == "cuda" else None
    model = Glm4vForConditionalGeneration.from_pretrained(
        base_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=device_map,
    )
    if device == "cpu":
        model.to("cpu")

    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, processor, model


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dev = None if args.device == "auto" else args.device
    device, dtype = pick_device_and_dtype(dev)

    tokenizer, processor, model = load_model_and_tokproc(args.base_model, device, dtype)

    test_path = Path(args.test_jsonl).resolve()
    out_root = Path(args.out_root).resolve()
    ensure_dir(out_root)

    rows: List[Dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    start = time.time()

    for idx, obj in enumerate(rows, 1):
        instruction = obj.get("instruction", "") or ""
        inp = obj.get("input", {}) or {}
        true_pddl = obj.get("output", "") or ""
        meta = obj.get("meta", {}) or {}

        dom_pddl = inp.get("domain_pddl", "") or ""
        dom_nl = inp.get("domain_nl", "") or ""
        prob_nl = inp.get("problem_nl", "") or ""

        sys_prompt = (
            instruction.strip() or args.system_prompt
            if args.use_instruction_as_system
            else args.system_prompt
        )

        domain_name = parse_domain_name(dom_pddl)
        domain_slug = slugify(domain_name)
        diff_tag = "d--"

        if "id" in meta and str(meta["id"]).strip():
            tail = f"id{str(meta['id']).strip()}"
        else:
            h = hashlib.sha1(
                ("\u241E".join([dom_pddl, dom_nl, prob_nl])).encode("utf-8")
            ).hexdigest()[:8]
            tail = h

        folder = out_root / f"{idx:06d}_{domain_slug}_{diff_tag}_{tail}"
        ensure_dir(folder)

        user_text = build_user_content(dom_pddl, dom_nl, prob_nl)
        prompt_text = render_prompt(tokenizer, processor, sys_prompt, user_text)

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
        eff_max_new = max(1, min(args.max_new_tokens, allowed_new))

        gen_kwargs = dict(
            max_new_tokens=eff_max_new,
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
        ans_ids = outputs[0, skip:]
        full_text = tokenizer.decode(ans_ids, skip_special_tokens=True)
        cleaned = extract_pddl_only(full_text)

        (folder / "domain.pddl").write_text(dom_pddl, encoding="utf-8")
        (folder / "true_answer.pddl").write_text(true_pddl, encoding="utf-8")
        (folder / "answer.pddl").write_text(cleaned, encoding="utf-8")
        (folder / "full_output.txt").write_text(full_text, encoding="utf-8")

    dur = time.time() - start
    print(f"Completed {len(rows)} samples in {dur:.1f}s. Output: {out_root}")


if __name__ == "__main__":
    main()
