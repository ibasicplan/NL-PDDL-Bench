# Code Release for NL-PDDL-Bench and PlanBench Experiments

This `code/` folder contains the complete **experimental codebase** used in our paper. It provides two parallel pipelines for evaluating **baseline** generation and **planner-in-the-loop** inference-time repair under a fixed classical planning backend. We place a strong emphasis on **reproducibility**: the repository includes scripts to generate model outputs, validate and solve them with **Fast Downward**, and compute the planner-grounded metrics reported in the paper.

During the **double-blind** review stage, we release the full evaluation and planner-in-the-loop inference code needed to reproduce the reported results. To preserve anonymity, we do not yet release fine-tuned model weights or full exact training hyperparameter configurations. Upon acceptance, we will publish fine-tuned checkpoints and complete training configs, including exact command lines and version pins, to enable full reproducibility.

---

## Folder Structure

```text
code/
  NL-PDDL-Bench/
    baseline/
    planner-in-the-loop/
  planbench/
    baseline/
    planner-in-the-loop/
```

- `NL-PDDL-Bench/` contains our benchmark evaluation pipeline on **NL-PDDL-Bench**.
- `planbench/` contains our re-implementation pipeline for **PlanBench-style** evaluation settings.
- Each benchmark provides both a `baseline/` setting and a `planner-in-the-loop/` setting.

---

## What Each Benchmark Contains

### NL-PDDL-Bench

This folder corresponds to the main benchmark in our paper. It evaluates natural language to PDDL problem generation and measures performance with planner-grounded metrics. It supports both baseline generation and planner-in-the-loop iterative repair.

### PlanBench

This folder mirrors PlanBench-style evaluation settings and serves as an additional benchmark for comparison. It uses the same general pipeline structure and the same classical planner backend for fair evaluation.

---

## Baseline vs Planner-in-the-Loop

Both benchmarks share the same high-level workflow:

1. Generate model outputs from natural language tasks  
2. Validate and solve using **Fast Downward**  
3. Save planner traces and compute planner-grounded metrics  

The difference is whether inference-time repair is enabled:

- **Baseline** runs generation once and evaluates directly.
- **Planner-in-the-loop** uses planner feedback to iteratively repair outputs and retry.

---

## Requirements

### Fast Downward

We use **Fast Downward** as the classical planner and validator backend.

- Set `FD_ROOT` to your Fast Downward root directory  
- Ensure it is built and runnable from that path  

### Python Environment

```bash
conda create -n nlpddl python=3.10 -y
conda activate nlpddl
pip install -r requirements.txt
```

---

## Expected Paths Used in Scripts

You may need to adapt paths depending on your environment.

- `TEST_JSONL` evaluation instances in JSONL format  
- `DATA_ROOT` PDDL generators and domain assets for evaluation  
- `FD_ROOT` Fast Downward root  
- `OUT_ROOT` output folder for generations and planner logs  
- `BASE_MODEL` model checkpoint or merged model directory  

---

## Running NL-PDDL-Bench Experiments

### Planner-in-the-Loop

```bash
python NL-PDDL-Bench/planner-in-the-loop/<MODEL>/run_pitl.py \
  --test_jsonl  <TEST_JSONL> \
  --data_root   <DATA_ROOT> \
  --out_root    <OUT_ROOT> \
  --base_model  <BASE_MODEL> \
  --fd_root     <FD_ROOT> \
  --fd_timeout_s 1800 \
  --max_retries 5 \
  --seed 123
```

### Baseline

```bash
python NL-PDDL-Bench/baseline/<MODEL>/run_baseline.py \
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

## Running PlanBench Experiments

### Planner-in-the-Loop

```bash
python planbench/planner-in-the-loop/<MODEL>/run_pitl.py \
  --test_jsonl  <TEST_JSONL> \
  --data_root   <DATA_ROOT> \
  --out_root    <OUT_ROOT> \
  --base_model  <BASE_MODEL> \
  --fd_root     <FD_ROOT> \
  --fd_timeout_s 1800 \
  --max_retries 5 \
  --seed 123
```

### Baseline

```bash
python planbench/baseline/<MODEL>/run_baseline.py \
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

### Reproducibility and Logging

- `--seed`  
  Fixes randomness for consistent evaluation

- `--out_root`  
  Saves all intermediate artifacts including raw outputs, planner logs, and retry traces

---

## Staged Release Policy for Finetuning

During double-blind review, we provide the full evaluation and planner-in-the-loop inference code. Fine-tuned checkpoints and full training hyperparameter configs are postponed to preserve anonymity. Upon acceptance, we will release:

- fine-tuned model checkpoints  
- full training configs and exact command lines  
- hashes and version pins for the software environment  

---

## Notes

If you encounter out-of-memory errors, reduce generation lengths or token budgets in your model scripts. If you observe version conflicts, ensure your environment uses conda-provided Python and PyTorch and avoids user-local overrides.
