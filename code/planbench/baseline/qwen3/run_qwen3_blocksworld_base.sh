#!/bin/bash
#SBATCH -J blocksworld_base
#SBATCH -o blocksworld_base.%j.out
#SBATCH -e blocksworld_base.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=120G
#SBATCH -p project
#SBATCH -A project

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1

module load miniconda
source activate llm_env

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"

cd /path/to/workdir

python run_blocksworld_base.py \
  --test_jsonl /path/to/dataset_blocksworld.jsonl \
  --out_root   /path/to/results/blocksworld/baseline \
  --base_model /path/to/models/qwen3-8b \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 2048 \
  --total_token_budget 16384
