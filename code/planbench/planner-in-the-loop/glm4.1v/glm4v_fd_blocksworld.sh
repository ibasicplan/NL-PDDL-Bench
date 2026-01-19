#!/bin/bash
#SBATCH -J job_fd_blocksworld
#SBATCH -o job_fd_blocksworld.%j.out
#SBATCH -e job_fd_blocksworld.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=160G
#SBATCH -p project
#SBATCH -A project

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

module load miniconda
eval "$(conda shell.bash hook)"
conda activate model_env

cd /path/to/workdir

FD_ROOT="/path/to/fast_downward"

python run_blocksworld_feedback.py \
  --test_jsonl /path/to/dataset_blocksworld.jsonl \
  --out_root   /path/to/output/blocksworld_feedback \
  --base_model /path/to/base_model \
  --lora_dir   /path/to/lora_adapter \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 12288 \
  --merge_lora \
  --use_instruction_as_system \
  --fd_root "${FD_ROOT}" \
  --fd_timeout_s 1800 \
  --max_retries 5
