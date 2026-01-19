#!/bin/bash
#SBATCH -J <JOB_NAME>
#SBATCH -o <JOB_NAME>.%j.out
#SBATCH -e <JOB_NAME>.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=128G
#SBATCH -p <PARTITION_NAME>
#SBATCH -A <ACCOUNT_NAME>

# Print debug info
echo "Job started on $(hostname) at $(date)"

set -euo pipefail
set +u
export SYS_SYSROOT=$(gcc -print-sysroot)

# Environment setup
source ~/.bashrc
module load miniconda
eval "$(conda shell.bash hook)"
conda activate <CONDA_ENV_NAME>
set -u
hash -r

# Prefer conda-provided torch / torchrun
export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

# Python runtime flags
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PIP_USER=0
export TOKENIZERS_PARALLELISM=false

# Threading
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=${OMP_NUM_THREADS}
export OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS}

# Distributed & NCCL configuration
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-29517}
export C10D_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

# CUDA memory fragmentation mitigation (important)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Offline mode
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE="/path/to/tmp/hfds_${SLURM_JOB_ID:-$$}"
mkdir -p "$HF_DATASETS_CACHE"

# Project root
cd /path/to/project_root

# Paths
BASE_MODEL="/path/to/models/base_model"
DATA_FILE="/path/to/data/dataset.jsonl"
OUTPUT_DIR="/path/to/outputs/sft_training"
mkdir -p "$OUTPUT_DIR"

# Launch distributed SFT training (explicit rendezvous)
python -m torch.distributed.run \
  --nnodes=1 \
  --nproc_per_node=4 \
  --rdzv-backend=c10d \
  --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \
  /path/to/sft_train.py \
  --base_model "$BASE_MODEL" \
  --data_file  "$DATA_FILE" \
  --output_dir "$OUTPUT_DIR" \
  --max_len 13000 \
  --max_len_eval 8192 \
  --per_device_bs 1 \
  --grad_accum 8 \
  --num_epochs 2 \
  --lr 1e-4 \
  --warmup_ratio 0.03 \
  --eval_size 2000 \
  --seed 42 \
  --grad_ckpt 1
  # If OOM persists, consider --no_eval or reduce --max_len_eval
