#!/bin/bash
#SBATCH -J job_blocksworld_base
#SBATCH -o job_blocksworld_base.%j.out
#SBATCH -e job_blocksworld_base.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH -p partition_name
#SBATCH -A account_name

set -euo pipefail

module load miniconda
eval "$(conda shell.bash hook)"
conda activate runtime_env
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

cd /path/to/project_root

SCRIPT=/path/to/project_root/run_blocksworld_base.py
TEST_JSONL=/path/to/datasets/dataset_blocksworld.jsonl
OUT_ROOT=/path/to/outputs/blocksworld/baseline/model
BASE_MODEL=/path/to/models/base_model

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --out_root "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384 \
  --device auto
