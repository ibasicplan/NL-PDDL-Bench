# NL-PDDL-Bench Code (Baseline & Planner-in-the-Loop)

This folder contains the **codebase** used in our paper for running **baseline** and **planner-in-the-loop** experiments on **NL-PDDL-Bench**. We place a strong emphasis on **reproducibility**: the repository provides end-to-end scripts to generate model outputs, validate and solve them with a fixed classical planning toolchain (**Fast Downward**), and compute the planner-grounded metrics reported in the paper.

During the **double-blind** review stage, we release the code required to reproduce the evaluation pipeline and the planner-in-the-loop inference-time repair behavior. To avoid prematurely disclosing identifying implementation details, we do not yet release fine-tuned model weights or the full exact hyperparameter configuration files used for SFT and DPO training. Upon acceptance, we will release fine-tuned checkpoints and complete training configs including all hyperparameters and exact command lines to enable byte-level reproducibility. This staged release policy is only for preserving anonymity and is not intended to limit reproduction.

---

## Repository Layout

```text
NL-PDDL-Bench/
  baseline/
    deepseek-code-v2/  deepseek-r1/  gemma3/  glm4.1v/  gpt-oss/  llama3.1/  qwen2.5/  qwen3/
  planner-in-the-loop/
    deepseek-code-v2/  deepseek-r1/  gemma3/  glm4.1v/  gpt-oss/  llama3.1/  qwen2.5/  qwen3/
```

Each model folder contains scripts and configs for running the corresponding setting. The planner-in-the-loop folder additionally includes inference-time repair with planner feedback and iterative retries.

---

## Requirements

### Fast Downward (Planner and Validator)

We use **Fast Downward** as the classical planner and validator backend.

- Set `FD_ROOT` to your Fast Downward root directory  
- Make sure the planner is built and runnable from that path  

### Python Environment

```bash
conda create -n nlpddl python=3.10 -y
conda activate nlpddl
pip install -r requirements.txt
```

---

## Data Paths Expected by Scripts

Please adapt the following paths to your environment:

- `TEST_JSONL` evaluation instances in JSONL format  
- `DATA_ROOT` PDDL generators and domain assets for evaluation  
- `FD_ROOT` Fast Downward root  
- `OUT_ROOT` output folder for generations and planner logs  
- `BASE_MODEL` your model checkpoint or merged model directory  

---

## Run: Planner-in-the-Loop Inference and Repair

Minimal example for generation, validation, and iterative repair

```bash
python finetune_test/test_gpt_oss_feedback.py \
  --test_jsonl  <TEST_JSONL> \
  --data_root   <DATA_ROOT> \
  --out_root    <OUT_ROOT> \
  --base_model  <BASE_MODEL> \
  --fd_root     <FD_ROOT> \
  --fd_timeout_s 1800 \
  --max_retries 5 \
  --seed 123 \
  --max_context_tokens 8192 \
  --max_new_tokens 8192 \
  --total_token_budget 13000
```

---

## Run: Baseline

Same pipeline but disable iterative repair

```bash
python <BASELINE_SCRIPT>.py \
  --test_jsonl  <TEST_JSONL> \
  --data_root   <DATA_ROOT> \
  --out_root    <OUT_ROOT> \
  --base_model  <BASE_MODEL> \
  --fd_root     <FD_ROOT> \
  --fd_timeout_s 1800 \
  --max_retries 0 \
  --seed 123
```

---

## Key Arguments

### Planner and Verification

- `--fd_root`  
  Path to **Fast Downward** used for validation and solving

- `--fd_timeout_s`  
  Planner timeout in seconds per instance

### Planner-in-the-Loop Behavior

- `--max_retries`  
  Maximum number of planner-guided repair attempts  
  Use `0` for baseline and a positive number for planner-in-the-loop

### Generation Budget

- `--max_context_tokens`  
  Context window budget for input and prompt

- `--max_new_tokens`  
  Maximum tokens generated per attempt

- `--total_token_budget`  
  Hard cap for context and generation combined

### Reproducibility and Logging

- `--seed`  
  Fixes randomness in decoding when applicable

- `--out_root`  
  Saves all intermediate artifacts including raw outputs, planner logs, and retry traces

---

## Staged Release: Finetuning Recipes (SFT and DPO)

During double-blind review, we provide the code paths to run finetuning while postponing the release of fine-tuned checkpoints and full training hyperparameter configs. Upon acceptance, we will publish both to support full reproducibility.

### SFT Skeleton Command

```bash
python -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=4 \
  /path/to/sft_train.py \
  --base_model <BASE_MODEL> \
  --data_file  <SFT_60K_JSONL> \
  --output_dir <SFT_OUT_DIR>
```

### DPO Skeleton Command

```bash
swift rlhf --rlhf_type dpo \
  --model   <SFT_MODEL_DIR> \
  --dataset <DPO_MESSAGES_JSONL> \
  --output_dir <DPO_OUT_DIR>
```

---

## Notes on Reproducibility

We aim to make reproduction straightforward:

- All evaluation uses a fixed classical planning backend  
- Outputs and planner logs are saved under `OUT_ROOT`  
- Planner-in-the-loop repair traces are preserved for debugging and analysis  

If you hit OOM, reduce `--max_new_tokens` or `--max_context_tokens`, or lower `--total_token_budget`.
