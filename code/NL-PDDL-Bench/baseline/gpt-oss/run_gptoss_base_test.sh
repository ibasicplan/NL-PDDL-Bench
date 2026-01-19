#!/bin/bash
#SBATCH -J <JOB_NAME>                 # job name
#SBATCH -o <JOB_NAME>.%j.out          # stdout
#SBATCH -e <JOB_NAME>.%j.err          # stderr
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH -p <PARTITION_NAME>
#SBATCH -A <ACCOUNT_NAME>

set -euo pipefail

# ====== Environment setup ======
module load miniconda
eval "$(conda shell.bash hook)"
conda activate <CONDA_ENV_NAME>
hash -r

# Use conda-provided python/torch only (avoid ~/.local override)
export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1

# CUDA memory fragmentation mitigation (optional)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Offline mode (if required)
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# ====== Paths ======
cd /path/to/project_root

SCRIPT=path/to/test_gptoss_base.py
TEST_JSONL=/path/to/test_dataset.jsonl
DATA_ROOT=/path/to/data_root
OUT_ROOT=/path/to/output_dir
BASE_MODEL=/path/to/base_model

mkdir -p "$OUT_ROOT"

# ====== Inference ======
python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root  "$DATA_ROOT" \
  --out_root   "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --seed 123 \
  --max_context_tokens 8192 \
  --max_new_tokens 8192 \
  --total_token_budget 13000 \
  --device auto
