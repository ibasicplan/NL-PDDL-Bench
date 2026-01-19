#!/bin/bash
#SBATCH -J qwen2_fd_feedback
#SBATCH -o qwen2_fd_feedback.%j.out
#SBATCH -e qwen2_fd_feedback.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=96
#SBATCH --mem=120G
#SBATCH -p project
#SBATCH -A project

set -euo pipefail

export PYTHONNOUSERSITE=1

module load miniconda
source activate qwen_env

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"

cd /path/to/workdir

python test_qwen2_problem_feedback.py \
  --test_jsonl /path/to/data/dataset_pddl_test.jsonl \
  --data_root  /path/to/data/pddl-generators \
  --out_root   /path/to/output/qwen2_fd \
  --base_model /path/to/models/qwen2-7b-instruct \
  --lora_dir   /path/to/lora/qwen2_lora \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384 \
  --merge_lora \
  --fd_root /path/to/fast-downward \
  --fd_timeout_s 1800 \
  --max_retries 5
