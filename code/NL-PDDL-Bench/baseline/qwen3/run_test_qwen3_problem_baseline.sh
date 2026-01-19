#!/bin/bash
#SBATCH -J job
#SBATCH -o job.%j.out
#SBATCH -e job.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=96
#SBATCH --mem=120G
#SBATCH -p <partition>
#SBATCH -A <account>

set -euo pipefail

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

module load miniconda
eval "$(conda shell.bash hook)"
conda activate <conda_env>
hash -r

export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

cd <workdir>

python <script>.py \
  --test_jsonl <test_jsonl> \
  --data_root  <data_root> \
  --out_root   <out_root> \
  --base_model <base_model> \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 16384
