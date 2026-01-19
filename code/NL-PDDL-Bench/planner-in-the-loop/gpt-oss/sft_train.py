#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import os

import sys

#os.environ['TRITON_KERNELS_PATH'] = os.path.expanduser('~/.cache/huggingface/hub/models--kernels-community--triton_kernels')

import argparse, time
from inspect import signature
import torch
import transformers
from datasets import load_dataset, load_from_disk, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq,
    Mxfp4Config,
)
from peft import LoraConfig, TaskType, get_peft_model

import triton

SYSTEM_PROMPT = (
    "You are a PDDL planning expert. "
    "Given the domain definition and a natural-language problem description, "
    "write the correct PDDL problem file."
)

def parse_args():
    p = argparse.ArgumentParser(description="SFT fine-tuning on gpt-oss-20b")
    p.add_argument("--base_model", type=str, required=True,
                   help="Path to pretrained model or model identifier from huggingface.co/models")
    p.add_argument("--data_file",  type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--max_len", type=int, default=8192)
    p.add_argument("--max_len_eval", type=int, default=4096, help="only applied to eval set to cut peak memory")
    p.add_argument("--min_prompt_tokens", type=int, default=64)
    p.add_argument("--per_device_bs", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--eval_size", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", type=int, default=1, help="1=enable gradient checkpointing")
    p.add_argument("--no_eval", action="store_true", help="disable mid-training evaluation to save memory")
    p.add_argument("--lora_rank", type=int, default=8,
                  help="LoRA rank (r)")
    p.add_argument("--lora_alpha", type=int, default=32,
                  help="LoRA alpha")

    # 量化相关
    p.add_argument("--use_4bit", action="store_true")
    p.add_argument("--use_flash_attn", action="store_true",help="Use FlashAttention-2")
    return p.parse_args()

def _to_text(x):
    if x is None: return ""
    if isinstance(x, str): return x
    if isinstance(x, (list, tuple)): return "\n".join(_to_text(v) for v in x)
    if isinstance(x, dict): return "\n".join(f"{k}:\n{_to_text(v)}" for k, v in x.items())
    return str(x)

def format_user_from_input(inp):
    if not isinstance(inp, dict):
        return _to_text(inp)
    parts = []
    if inp.get("domain_pddl"): parts.append("### Domain PDDL\n" + _to_text(inp["domain_pddl"]))
    if inp.get("domain_nl"):   parts.append("### Domain (Natural Language)\n" + _to_text(inp["domain_nl"]))
    if inp.get("problem_nl"):  parts.append("### Problem (Natural Language)\n" + _to_text(inp["problem_nl"]))
    if not parts: parts.append(_to_text(inp))
    return "\n\n".join(parts)

def build_messages(user_text: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_text},
    ]

def main():
    args = parse_args()

    # Initialize distributed environment
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (rank == 0)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        print(f"GPU Device: {torch.cuda.current_device()}")
        print(f"GPU Name: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.memory_allocated()/1024**2:.2f}MB / {torch.cuda.memory_reserved()/1024**2:.2f}MB")

    # Set random seed
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True # 允许 TF32（对显存无害）

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, use_fast=False, trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    proc_dir = os.path.join(args.output_dir, "proc_ds")
    ready_flag = os.path.join(proc_dir, "_READY")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    MAX_LEN = args.max_len
    MAX_LEN_EVAL = min(args.max_len_eval, args.max_len)
    MIN_PROMPT_TOKENS = args.min_prompt_tokens
    # 
    print("\n===== Tokenizer =====")
    print(f"Tokenizer Loaded: {tokenizer.__class__.__name__}")
    print(f"Tokenizer Vocab Size: {len(tokenizer)}")
    print(f"Tokenizer Pad Token: {tokenizer.pad_token}")
    print(f"Tokenizer EOS Token: {tokenizer.eos_token}")

    def encode(example):
        user_txt = format_user_from_input(example.get("input"))
        out_txt  = _to_text(example.get("output"))

        prompt_text = tokenizer.apply_chat_template(
            build_messages(user_txt),
            tokenize=False,
            add_generation_prompt=True,
        )

        eos_id = tokenizer.eos_token_id
        max_ans = max(1, MAX_LEN - MIN_PROMPT_TOKENS - 1)
        ans_enc = tokenizer(out_txt + "<|eot_id|>", add_special_tokens=False,
                            truncation=True, max_length=max_ans)
        ans_ids  = ans_enc["input_ids"]
        ans_mask = ans_enc["attention_mask"]

        prompt_budget = max(1, MAX_LEN - len(ans_ids) - 1)
        prm_enc = tokenizer(prompt_text, add_special_tokens=False,
                            truncation=True, max_length=prompt_budget)
        prm_ids  = prm_enc["input_ids"]
        prm_mask = prm_enc["attention_mask"]

        input_ids      = prm_ids + ans_ids + [eos_id]
        attention_mask = prm_mask + ans_mask + [1]
        labels         = [-100]*len(prm_ids) + ans_ids + [eos_id]

        if len(input_ids) > MAX_LEN:
            cut = len(input_ids) - MAX_LEN
            input_ids      = input_ids[cut:]
            attention_mask = attention_mask[cut:]
            labels         = labels[cut:]

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    def trim_eval(example):
        cap = MAX_LEN_EVAL
        for k in ("input_ids","attention_mask","labels"):
            x = example[k]
            if len(x) > cap:
                cut = len(x) - cap
                example[k] = x[cut:]
        return example

    if os.path.isdir(proc_dir) and (Path(proc_dir) / "state.json").exists():
        dsdict = load_from_disk(proc_dir)
        train_ds = dsdict["train"]
        eval_ds = dsdict.get("test") or dsdict.get("eval")
        # 只在内存中对 eval 进行二次裁剪
        if (eval_ds is not None) and (MAX_LEN_EVAL < MAX_LEN):
            eval_ds = eval_ds.map(trim_eval, num_proc=1)
    else:
        if is_main:
            raw = load_dataset("json", data_files=args.data_file, split="train")
            if args.no_eval:
                train_raw, eval_raw = raw, None
            else:
                n_total = len(raw)
                test_size = min(args.eval_size, max(1, n_total - 1))
                split = raw.train_test_split(test_size=test_size, seed=args.seed)
                train_raw, eval_raw = split["train"], split["test"]

            _ = raw.select(range(min(2, len(raw)))).map(encode, remove_columns=raw.column_names)
            print("Mini map OK, start full mapping...")

            MAP_NUM_PROC = min(8, max(1, os.cpu_count() // 4))
            train_ds = train_raw.map(encode, remove_columns=train_raw.column_names, num_proc=MAP_NUM_PROC)
            if eval_raw is not None:
                eval_ds  =  eval_raw.map(encode,  remove_columns= eval_raw.column_names,  num_proc=MAP_NUM_PROC)
                if MAX_LEN_EVAL < MAX_LEN:
                    eval_ds = eval_ds.map(trim_eval, num_proc=1)
                dsdict = DatasetDict({"train": train_ds, "test": eval_ds})
            else:
                dsdict = DatasetDict({"train": train_ds})

            Path(proc_dir).mkdir(parents=True, exist_ok=True)
            dsdict.save_to_disk(proc_dir)
            Path(ready_flag).write_text("ok")
        else:
            # 其他 rank 等待
            t0 = time.time()
            while not (os.path.isdir(proc_dir) and os.path.exists(ready_flag)):
                time.sleep(2)
                if time.time() - t0 > 3600:
                    raise TimeoutError(f"Timeout waiting for preprocessed dataset at {proc_dir}")
            dsdict = load_from_disk(proc_dir)
            train_ds = dsdict["train"]
            eval_ds = dsdict.get("test") or dsdict.get("eval")
            if (eval_ds is not None) and (MAX_LEN_EVAL < MAX_LEN):
                eval_ds = eval_ds.map(trim_eval, num_proc=1)

    quantization_config = Mxfp4Config(dequantize=True)
    model_kwargs = dict(
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        use_cache=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        revision="main",
        low_cpu_mem_usage=True,
        local_files_only=True,
        **model_kwargs
    )

    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        inference_mode=False,
        r=8, lora_alpha=32, lora_dropout=0.05,
    )
    model = get_peft_model(model, peft_cfg)
    if is_main:
        model.print_trainable_parameters()

    if hasattr(model, 'peft_config'):
        print(f"LoRA Config: {model.peft_config}")

    ta_sig = signature(TrainingArguments.__init__)
    def ok(name): return (name in ta_sig.parameters)
    TA = dict(output_dir=args.output_dir)
    def set_t(k,v):
        if ok(k): TA[k]=v

    # —— 关键：评估更省显存 —— #
    set_t("per_device_train_batch_size", args.per_device_bs)
    set_t("per_device_eval_batch_size", 1)          # 固定为 1，显著降低评估峰值
    set_t("eval_accumulation_steps", 1)             # 不囤积 logits
    set_t("prediction_loss_only", True)             # 仅算 loss（transformers 会自动走这个分支）

    set_t("gradient_accumulation_steps", args.grad_accum)
    set_t("num_train_epochs", args.num_epochs)
    set_t("learning_rate", args.lr)
    set_t("warmup_ratio", args.warmup_ratio)
    set_t("lr_scheduler_type", "cosine")
    set_t("bf16", True); set_t("fp16", False)
    set_t("gradient_checkpointing", bool(args.grad_ckpt))
    set_t("group_by_length", True)
    set_t("remove_unused_columns", False)
    set_t("report_to", "none")
    set_t("seed", args.seed); set_t("data_seed", args.seed)

    set_t("save_steps", 1000); set_t("save_total_limit", 5)
    set_t("ddp_find_unused_parameters", False)
    set_t("optim", "adamw_torch_fused")
    set_t("max_grad_norm", 1.0)
    set_t("logging_first_step", True)

    if args.no_eval or (eval_ds is None):
        if ok("evaluation_strategy"): set_t("evaluation_strategy", "no")
        set_t("load_best_model_at_end", False)
    else:
        if ok("evaluation_strategy"):
            set_t("evaluation_strategy", "steps")
            set_t("eval_steps", 1000)
            set_t("load_best_model_at_end", True)
            set_t("metric_for_best_model", "eval_loss")
            set_t("greater_is_better", False)
        if ok("logging_strategy"):
            set_t("logging_strategy", "steps"); set_t("logging_steps",50)
        else:
            set_t("logging_steps", 50)
        if ok("save_strategy"):
            set_t("save_strategy", "steps")

    args_t = TrainingArguments(**TA)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, pad_to_multiple_of=8)

    trainer_kwargs = dict(
        model=model,
        args=args_t,
        train_dataset=train_ds,
        data_collator=data_collator,
    )
    if not (args.no_eval or (eval_ds is None)):
        trainer_kwargs["eval_dataset"] = eval_ds

    trainer = Trainer(**trainer_kwargs)

    resume = None
    try:
        ckpts = sorted(Path(args.output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts: resume = str(ckpts[-1])
    except Exception:
        pass

    if is_main:
        print(f"[Info] transformers={transformers.__version__}")
    trainer.train(resume_from_checkpoint=resume)
    if is_main:
        trainer.save_model(args.output_dir)
        print("Done. LoRA adapter saved to:", args.output_dir)

if __name__ == "__main__":
    main()

