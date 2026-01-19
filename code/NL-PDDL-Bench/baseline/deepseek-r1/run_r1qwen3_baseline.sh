#!/bin/bash
#SBATCH -J job_baseline
#SBATCH -o job_baseline.%j.out
#SBATCH -e job_baseline.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=120G
#SBATCH -p <partition>
#SBATCH -A <account>

set -euo pipefail

module load miniconda
eval "$(conda shell.bash hook)"

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-INTEL}"

conda activate <conda_env_name>
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

cd <workdir>

SCRIPT=<path_to_script>
TEST_JSONL=<path_to_test_jsonl>
DATA_ROOT=<path_to_data_root>
OUT_ROOT=<path_to_output_root>
BASE_MODEL=<path_to_base_model>
FD_ROOT=<path_to_fast_downward_root>

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root  "$DATA_ROOT" \
  --out_root   "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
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
  --fd_timeout_s 1800

echo "Job submitted."
