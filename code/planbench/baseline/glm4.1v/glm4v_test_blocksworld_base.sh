#!/bin/bash
#SBATCH -J job_glm4v_base
#SBATCH -o job_glm4v_base.%j.out
#SBATCH -e job_glm4v_base.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=120G
#SBATCH -p project
#SBATCH -A project

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

module load miniconda
eval "$(conda shell.bash hook)"
conda activate glm_env

cd /path/to/workdir

python run_blocksworld_base.py \
  --test_jsonl /path/to/data/dataset_blocksworld.jsonl \
  --out_root   /path/to/output/blocksworld/baseline/glm4v \
  --base_model /path/to/models/glm4v-base \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 12288 \
  --use_instruction_as_system
