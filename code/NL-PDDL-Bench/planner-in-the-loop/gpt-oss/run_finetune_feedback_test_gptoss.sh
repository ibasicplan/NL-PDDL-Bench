#!/bin/bash
#SBATCH -J <JOB_NAME>                # job name
#SBATCH -o <JOB_NAME>.%j.out         # stdout
#SBATCH -e <JOB_NAME>.%j.err         # stderr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=128G
#SBATCH -p <PARTITION_NAME>
#SBATCH -A <ACCOUNT_NAME>

set -euo pipefail
set +u
# ===== Environment setup =====
module load miniconda
eval "$(conda shell.bash hook)"
conda activate <CONDA_ENV_NAME>
set -u
hash -r

# Use conda-provided python/torch only (avoid ~/.local override)
export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

# Environment & stability
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Offline mode (if required)
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# ===== Paths =====
cd <PROJECT_ROOT>

SCRIPT=<PROJECT_ROOT>/finetune_test/test_gpt_oss_feedback.py
TEST_JSONL=<PROJECT_ROOT>/test/baseline/test_dataset.jsonl
DATA_ROOT=<PROJECT_ROOT>/test/pddl_test_generators
OUT_ROOT=<PROJECT_ROOT>/finetune_test/feedback_retries_5
BASE_MODEL=<PROJECT_ROOT>/merge_model/<MERGED_MODEL_NAME>
FD_ROOT=<PROJECT_ROOT>/downward

mkdir -p "$OUT_ROOT"

# ===== Run inference =====
python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root  "$DATA_ROOT" \
  --out_root   "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --seed 123 \
  --max_context_tokens 8192 \
  --max_new_tokens 8192 \
  --total_token_budget 13000 \
  --device auto \
  --fd_root "$FD_ROOT" \
  --fd_timeout_s 1800 \
  --max_retries 5
