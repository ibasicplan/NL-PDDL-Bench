#!/bin/bash
#SBATCH -J job_fd
#SBATCH -o job_fd.%j.out
#SBATCH -e job_fd.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=120G
#SBATCH -p project
#SBATCH -A project

set -euo pipefail

module load miniconda
eval "$(conda shell.bash hook)"

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-INTEL}"

conda activate env_fd
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

cd /path/to/workdir

SCRIPT=/path/to/script.py
TEST_JSONL=/path/to/dataset_test.jsonl
DATA_ROOT=/path/to/data_root
OUT_ROOT=/path/to/output
BASE_MODEL=/path/to/base_model
LORA_DIR=/path/to/lora_adapter
FD_ROOT=/path/to/fast_downward

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root "$DATA_ROOT" \
  --out_root "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --lora_dir "$LORA_DIR" \
  --merge_lora \
  --system_prompt "You are a PDDL planning expert. Given the domain definition and a natural-language problem description, write the correct PDDL problem file.
Rules:
- Output ONLY one valid PDDL s-expression starting with \"(define\".
- No explanations or comments. No code fences. No extra text.
- All objects used in :init/:goal must be declared in :objects with correct types.
- Facts must use predicates declared in the domain with correct arity/types." \
  --seed 123 \
  --max_context_tokens 12000 \
  --max_new_tokens 4096 \
  --total_token_budget 16384 \
  --device auto \
  --fd_root "$FD_ROOT" \
  --fd_timeout_s 1800 \
  --max_retries 5
