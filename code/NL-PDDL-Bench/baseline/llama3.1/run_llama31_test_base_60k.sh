#!/bin/bash
#SBATCH -J job
#SBATCH -o job.%j.out
#SBATCH -e job.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH -p project
#SBATCH -A project

set -euo pipefail

module load miniconda
eval "$(conda shell.bash hook)"
conda activate ENV_NAME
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

SCRIPT=/path/to/test_llama31_problem_60k_base.py
TEST_JSONL=/path/to/dataset_pddl_test.jsonl
DATA_ROOT=/path/to/pddl-generators-main
OUT_ROOT=/path/to/llm_result_baseline/llama31_60k
BASE_MODEL=/path/to/llama3.1-8b-instruct

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root  "$DATA_ROOT" \
  --out_root   "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384 \
  --device auto
