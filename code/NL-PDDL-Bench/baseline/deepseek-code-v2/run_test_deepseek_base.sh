#!/bin/bash
#SBATCH -J job
#SBATCH -o job.%j.out
#SBATCH -e job.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH -p <partition>
#SBATCH -A <account>

set -e -o pipefail

set +u
source /etc/profile.d/modules.sh 2>/dev/null || true
module load miniconda/<version> 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate <conda_env>
set -u
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd <workdir>

SCRIPT=<path_to_script.py>
TEST_JSONL=<path_to_test_jsonl>
DATA_ROOT=<path_to_data_root>
OUT_ROOT=<path_to_output_root>
BASE_MODEL=<path_to_base_model>

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root  "$DATA_ROOT" \
  --out_root   "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --seed 123 \
  --max_context_tokens 4096 \
  --max_new_tokens 2048 \
  --total_token_budget 4096 \
  --device auto
