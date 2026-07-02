#!/bin/bash

set -euo pipefail
set -x

# ============================================================
# 1. 工作目錄 & 環境
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if WORKDIR="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)"; then
    :
else
    WORKDIR="$SCRIPT_DIR"
    while [ "$WORKDIR" != "/" ] && [ ! -f "$WORKDIR/scripts/main_pretrain.py" ] && [ ! -f "$WORKDIR/scripts/main_train.py" ]; do
        WORKDIR="$(dirname "$WORKDIR")"
    done
    if [ ! -f "$WORKDIR/scripts/main_pretrain.py" ] && [ ! -f "$WORKDIR/scripts/main_train.py" ]; then
        echo "Error: could not locate repo root containing scripts/main_pretrain.py or scripts/main_train.py from $SCRIPT_DIR" >&2
        exit 1
    fi
fi
cd "$WORKDIR"

export PYTHONPATH="$WORKDIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

# DDP / NCCL 設定
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCHELASTIC_ERROR_FILE="$WORKDIR/logs/elastic_${SLURM_JOB_ID:-0}_${SLURM_NODEID:-0}.json"
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export WANDB_MODE=offline

# ============================================================
# 2. GPU / 節點設定 (從 SLURM 自動偵測)
# ============================================================
GPUS_NUM=${SLURM_GPUS_ON_NODE:-1}
NNODES=${SLURM_NNODES:-1}
NODE_RANK=${SLURM_NODEID:-0}
MASTER_ADDR=${MASTER_ADDR:-$(scontrol show hostnames "$SLURM_NODELIST" 2>/dev/null | head -n 1 || echo "localhost")}
MASTER_PORT=${MASTER_PORT:-9527}

# ============================================================
# 3. 超參數 — 修改這裡即可
# ============================================================
BATCH_SIZE=8
ACCUM_STEPS=2
NUM_EPOCHS=100
PHASE1_EPOCHS=30
PHASE2_EPOCHS=40
OUTPUT_DIR="./runs"
CKPT_DIR="./checkpoints"
DATASET="LIDC"
MODEL="DinoV2ClassifierSlice"
FOLD=0

# ============================================================
# 4. 印出當前環境資訊
# ============================================================
TOTAL_GPUS=$((GPUS_NUM * NNODES))
EFF_BATCH=$((BATCH_SIZE * ACCUM_STEPS * TOTAL_GPUS))

echo "============================================"
echo "  SSL Comparison — MST ($MODEL) on $DATASET"
echo "============================================"
echo "Hostname       : $(hostname)"
echo "Date           : $(date)"
echo "SLURM_JOB_ID   : ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST : ${SLURM_NODELIST:-N/A}"
echo "SLURM_NODEID   : ${SLURM_NODEID:-N/A}"
echo "NNODES         : $NNODES"
echo "GPUS_PER_NODE  : $GPUS_NUM"
echo "TOTAL_GPUS     : $TOTAL_GPUS"
echo "NODE_RANK      : $NODE_RANK"
echo "MASTER_ADDR    : $MASTER_ADDR"
echo "MASTER_PORT    : $MASTER_PORT"
echo "Model          : $MODEL"
echo "Fold           : $FOLD"
echo "Epochs         : $NUM_EPOCHS"
echo "Batch size     : $BATCH_SIZE (micro) x $ACCUM_STEPS (accum) x $TOTAL_GPUS (GPUs) = $EFF_BATCH (effective)"
echo "============================================"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi || true

echo "Testing connectivity to MASTER_ADDR=$MASTER_ADDR ..."
ping -c 1 -W 2 "$MASTER_ADDR" || echo "WARNING: Cannot ping master node!"

# ============================================================
# 5. 共用 torchrun 啟動函式
# ============================================================
mkdir -p "$WORKDIR/logs/torchrun_${SLURM_JOB_ID:-0}"

run_pretrain() {
    local METHOD_NAME="$1"
    shift
    echo ""
    echo "=========================================="
    echo "  [$METHOD_NAME] Starting..."
    echo "=========================================="
    torchrun \
        --tee 3 \
        --redirects 3 \
        --log-dir "$WORKDIR/logs/torchrun_${SLURM_JOB_ID:-0}" \
        --nproc_per_node="$GPUS_NUM" \
        --nnodes="$NNODES" \
        --node_rank="$NODE_RANK" \
        --master_addr="$MASTER_ADDR" \
        --master_port="$MASTER_PORT" \
        scripts/main_pretrain.py \
        --fold "$FOLD" \
        "$@" \
    || { echo "Error: [$METHOD_NAME] torchrun failed on node $(hostname)" >&2; }
    echo "  [$METHOD_NAME] Done. $(date)"
    echo "=========================================="
}

# ============================================================
# 6. 依序執行 5 個 SSL 方法
# ============================================================

# [1/5] VICReg (Two-Steps: 3-phase training — Ours)
run_pretrain "VICReg-TwoSteps" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method vicreg \
    --two_steps \
    --accum_steps "$ACCUM_STEPS" \
    --phase1_epochs "$PHASE1_EPOCHS" \
    --phase2_epochs "$PHASE2_EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

# [2/5] VICReg (End-to-End)
run_pretrain "VICReg-E2E" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method vicreg \
    --accum_steps "$ACCUM_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

# [3/5] SimSiam
run_pretrain "SimSiam" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method simsiam \
    --accum_steps "$ACCUM_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

# [4/5] MoCo v2
run_pretrain "MoCo-v2" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method moco \
    --accum_steps "$ACCUM_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

# [5/5] VoCo
run_pretrain "VoCo" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method voco \
    --accum_steps "$ACCUM_STEPS" \
    --voco_base_z 32 \
    --voco_sub_z 16 \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

# ============================================================
echo ""
echo "============================================"
echo "  All 5 SSL methods completed! $(date)"
echo "  Results in: $OUTPUT_DIR"
echo "  Checkpoints in: $CKPT_DIR"
echo "============================================"
