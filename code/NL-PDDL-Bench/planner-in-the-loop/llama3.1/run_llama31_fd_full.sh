#!/bin/bash
#SBATCH -J job_fd_full
#SBATCH -o job_fd_full.%j.out
#SBATCH -e job_fd_full.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=96
#SBATCH --mem=120G
#SBATCH -p project
#SBATCH -A project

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

cd /path/to/workdir

SCRIPT=/path/to/workdir/test_model_problem_feedback.py
TEST_JSONL=/path/to/data/dataset_test.jsonl
DATA_ROOT=/path/to/data
OUT_ROOT=/path/to/output/results_with_fd/model_run
BASE_MODEL=/path/to/models/base_model
LORA_DIR=/path/to/models/lora_adapter
FD_ROOT=/path/to/planner

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root  "$DATA_ROOT" \
  --out_root   "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --lora_dir   "$LORA_DIR" \
  --merge_lora \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384 \
  --device auto \
  --fd_root "$FD_ROOT" \
  --fd_timeout_s 1800 \
  --max_retries 5
