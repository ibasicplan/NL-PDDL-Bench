#!/bin/bash
#SBATCH -J job
#SBATCH -o job.%j.out
#SBATCH -e job.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=120G
#SBATCH -p project3
#SBATCH -A project3

set -euo pipefail

export BITSANDBYTES_DISABLED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

module load miniconda
eval "$(conda shell.bash hook)"
conda activate glm4v_env

cd /path/to/workdir

python /path/to/test_glm4v_problem_60k_base.py \
  --test_jsonl /path/to/dataset_pddl_test.jsonl \
  --data_root  /path/to/pddl-generators-main \
  --out_root   /path/to/llm_result_baseline/glm4v_60k \
  --base_model /path/to/models/glm4v/GLM-4.1V-9B-Thinking \
  --seed 123 \
  --max_context_tokens 11000 \
  --max_new_tokens 8192 \
  --total_token_budget 12288
