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

set +u
source /etc/profile.d/modules.sh 2>/dev/null || true
module load miniconda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ENV_NAME
set -u
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /path/to/workdir

SCRIPT=/path/to/test_deepseek_problem_feedback.py
TEST_JSONL=/path/to/dataset_pddl_test.jsonl
DATA_ROOT=/path/to/pddl-generators-main
OUT_ROOT=/path/to/llm_result_with_fd/deepseek_coder_v2_60k
BASE_MODEL=/path/to/models/deepseek/DeepSeek-Coder-V2-Lite-Instruct
LORA_DIR=/path/to/finetuned_lora
FD_ROOT=/path/to/downward

mkdir -p "$OUT_ROOT"

python "$SCRIPT" \
  --test_jsonl "$TEST_JSONL" \
  --data_root "$DATA_ROOT" \
  --out_root "$OUT_ROOT" \
  --base_model "$BASE_MODEL" \
  --lora_dir "$LORA_DIR" \
  --merge_lora \
  --seed 123 \
  --max_context_tokens 4096 \
  --max_new_tokens 2048 \
  --total_token_budget 4096 \
  --device auto \
  --fd_root "$FD_ROOT" \
  --fd_timeout_s 1800 \
  --max_retries 5
