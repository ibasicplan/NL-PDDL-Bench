#!/bin/bash
#SBATCH -J job
#SBATCH -o job.%j.out
#SBATCH -e job.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=96
#SBATCH --mem=120G
#SBATCH -p project3
#SBATCH -A project3

set -euo pipefail

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export BITSANDBYTES_DISABLED=1

module load miniconda
eval "$(conda shell.bash hook)"
conda activate qwen_env
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"

cd /path/to/workdir

python test_qwen2_problem_baseline.py \
  --test_jsonl /path/to/dataset_pddl_test.jsonl \
  --data_root  /path/to/pddl-generators-main \
  --out_root   /path/to/outputs/qwen2_60k \
  --base_model /path/to/models/Qwen2-7B-Instruct \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384
