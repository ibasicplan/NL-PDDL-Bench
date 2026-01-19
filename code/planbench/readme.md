# PlanBench Code (Baseline & Planner-in-the-Loop)

This folder contains the **codebase** used in our experiments on **PlanBench** under two settings: **baseline** and **planner-in-the-loop (PITL)**. We focus on **reproducibility** and provide scripts to run end-to-end evaluation, including model generation, planner-based validation and solving with **Fast Downward**, and result logging for all intermediate artifacts.

During the **double-blind** review stage, we release the code required to reproduce the evaluation pipeline and planner-in-the-loop inference-time repair behavior. Fine-tuned checkpoints and the full training hyperparameter configurations will be released after acceptance to support complete reproducibility.

---

## Repository Layout

```text
planbench/
  baseline/
    glm4.1v/  llama3.1/  qwen3/
  planner-in-the-loop/
    glm4.1v/  llama3.1/  qwen3/
```

Each model folder contains runnable scripts and configuration files for the corresponding setting. The planner-in-the-loop version adds iterative repair using planner feedback and retry traces.

---

## Requirements

### Fast Downward

We use **Fast Downward** as the planner and validator backend.

- Set `FD_ROOT` to your Fast Downward directory
- Make sure Fast Downward is built and runnable from that path

### Python Environment

```bash
conda create -n planbench python=3.10 -y
conda activate planbench
pip install -r requirements.txt
```

---

## Data and Paths

Please adapt these paths to your environment.

- `TEST_JSONL` for evaluation instances
- `DATA_ROOT` for PlanBench domain assets and generators
- `FD_ROOT` for Fast Downward
- `OUT_ROOT` for model outputs and planner logs
- `BASE_MODEL` for the model checkpoint directory

All scripts write intermediate artifacts into `OUT_ROOT`, including raw generations and planner traces.

---

## Run: Planner-in-the-Loop Inference and Repair

```bash
python <PITL_SCRIPT>.py \
  --test_jsonl  <TEST_JSONL> \
  --data_root   <DATA_ROOT> \
  --out_root    <OUT_ROOT> \
  --base_model  <BASE_MODEL> \
  --fd_root     <FD_ROOT> \
  --fd_timeout_s 1800 \
  --max_retries 5 \
  --seed 123
```

---

## Run: Baseline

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
  Path to Fast Downward

- `--fd_timeout_s`  
  Timeout per instance for planner validation and solving

### Planner-in-the-Loop Repair

- `--max_retries`  
  Maximum number of planner-guided repair attempts  
  Use `0` for baseline and a positive number for PITL

### Reproducibility

- `--seed`  
  Controls randomness in generation when applicable

- `--out_root`  
  Saves generations, planner logs, and retry traces for analysis and debugging

---

## Notes

If you encounter out-of-memory errors, reduce generation length parameters in the model-specific scripts. If you see environment inconsistencies on clusters, ensure your Python and Torch come from the active conda environment rather than local user installs.
