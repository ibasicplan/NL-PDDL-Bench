#!/bin/bash
#SBATCH -J glm_fd_job
#SBATCH -o glm_fd_job.%j.out
#SBATCH -e glm_fd_job.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=48
#SBATCH --mem=160G
#SBATCH -p project
#SBATCH -A project

set -euo pipefail

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

module load miniconda
eval "$(conda shell.bash hook)"
conda activate llm_env

WORKDIR=/path/to/workdir
SCRIPT=${WORKDIR}/run_glm_feedback.py
TEST_JSONL=${WORKDIR}/data/test.jsonl
DATA_ROOT=${WORKDIR}/data/pddl_data
OUT_ROOT=${WORKDIR}/outputs/glm_fd
BASE_MODEL=${WORKDIR}/models/glm4v_base
LORA_DIR=${WORKDIR}/models/glm4v_lora
FD_ROOT=${WORKDIR}/planner

mkdir -p "${OUT_ROOT}"
cd "${WORKDIR}"

python "${SCRIPT}" \
  --test_jsonl "${TEST_JSONL}" \
  --data_root "${DATA_ROOT}" \
  --out_root "${OUT_ROOT}" \
  --base_model "${BASE_MODEL}" \
  --lora_dir "${LORA_DIR}" \
  --merge_lora \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 12288 \
  --device auto \
  --fd_root "${FD_ROOT}" \
  --fd_timeout_s 1800 \
  --max_retries 5
