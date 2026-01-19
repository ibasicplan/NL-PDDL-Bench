echo "Job started on $(hostname) at $(date)"

set -euo pipefail
set +u
export SYS_SYSROOT=$(gcc -print-sysroot)

export CUDA_VISIBLE_DEVICES="1,2,3,4"
# Swift-specific: disable device_map to avoid DeepSpeed/liger_kernel conflicts
export NPROC_PER_NODE=4

# Environment initialization
source ~/.bashrc

eval "$(conda shell.bash hook)"
conda activate <CONDA_ENV_NAME>  # Create if not exists

set -u
hash -r

# Prefer conda-provided torch/torchrun
export PATH="$CONDA_PREFIX/bin:$(echo "$PATH" | tr ':' '\n' | grep -v "$HOME/.local/bin" | paste -sd:)"
hash -r

# Python runtime configuration
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PIP_USER=0
export TOKENIZERS_PARALLELISM=false
export TORCH_DISABLE_OPERATOR_REGISTRATION=1
export TORCHVISION_DISABLE_OPERATOR_REGISTRATION=1

# Threading
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=${OMP_NUM_THREADS}
export OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS}

# Distributed & NCCL settings
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-29700}
export C10D_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

# CUDA memory fragmentation mitigation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# HuggingFace offline cache
export HF_HOME=/path/to/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p "$HF_DATASETS_CACHE"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Project paths
BASE_DIR="/path/to/project_root"
MODEL_DIR="/path/to/model"
OUTPUT_DIR="$BASE_DIR/outputs/dpo_training"
DPO_MESSAGE_DATA="$BASE_DIR/data/dpo_messages.jsonl"


echo "Begin DPO finetuning..."

# Run Swift DPO training
swift rlhf --rlhf_type dpo \
    --deepspeed zero3 \
    --model "$MODEL_DIR" \
    --dataset "$DPO_MESSAGE_DATA" \
    --split_dataset_ratio 0.05 \
    --truncation_strategy left \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 5e-5 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 8 \
    --save_strategy steps \
    --save_steps 1000 \
    --save_total_limit 3 \
    --logging_steps 50 \
    --max_length 13000 \
    --output_dir "$OUTPUT_DIR" \
    --warmup_ratio 0.03 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --use_liger_kernel true \
    --attn_impl flash_attn \
    --load_from_cache_file true \
    --gradient_checkpointing true \
    --loss_scale ignore_empty_think \
    --model_name <MODEL_ALIAS>

echo "DPO training completed, output saved to: $OUTPUT_DIR"
