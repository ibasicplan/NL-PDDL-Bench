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

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1

module load miniconda
source activate env_qwen3

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"

cd /path/to/workdir

python run_qwen3_feedback.py \
  --test_jsonl /path/to/data/dataset_test.jsonl \
  --data_root  /path/to/data \
  --out_root   /path/to/output/qwen3 \
  --base_model /path/to/models/qwen3-8b \
  --lora_dir   /path/to/models/qwen3_lora \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384 \
  --merge_lora \
  --fd_root /path/to/fast_downward \
  --fd_timeout_s 1800 \
  --max_retries 5
