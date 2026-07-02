#!/bin/bash
# ============================================================
# SSL comparison under the same L2GSSL pretrain setting
#   default: LIDC fold 0, batch_size 8, accum_steps 2, 100 epochs
#
# This script intentionally fails fast. If one method crashes, the script
# stops there instead of printing a misleading "Done" message.
# ============================================================

set -euo pipefail
set -x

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
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export WANDB_MODE=${WANDB_MODE:-offline}

GPUS_NUM=${SLURM_GPUS_ON_NODE:-1}
NNODES=${SLURM_NNODES:-1}
NODE_RANK=${SLURM_NODEID:-0}
MASTER_ADDR=${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_NODELIST:-}" 2>/dev/null | head -n 1 || echo "localhost")}
MASTER_PORT=${MASTER_PORT:-9527}

DATASET=${DATASET:-LIDC}
MODEL=${MODEL:-DinoV2ClassifierSlice}
FOLD=${FOLD:-0}
DATA_ROOT=${DATA_ROOT:-/work/ykmchen1003/LIDC-IDRI/}

BATCH_SIZE=${BATCH_SIZE:-8}
ACCUM_STEPS=${ACCUM_STEPS:-2}
NUM_EPOCHS=${NUM_EPOCHS:-100}
PHASE1_EPOCHS=${PHASE1_EPOCHS:-30}
PHASE2_EPOCHS=${PHASE2_EPOCHS:-40}
OUTPUT_DIR=${OUTPUT_DIR:-./runs_l2gssl_setting}
CKPT_DIR=${CKPT_DIR:-./checkpoints_l2gssl_setting}
PROJECTOR_DIM=${PROJECTOR_DIM:-4096}
NORM=${NORM:-ln}
DINOV2_PRETRAINED=${DINOV2_PRETRAINED:-0}

case "${DINOV2_PRETRAINED,,}" in
    1|true|yes|y|on) DINO_PRETRAIN_ARGS=(--dinov2_pretrained) ;;
    0|false|no|n|off) DINO_PRETRAIN_ARGS=() ;;
    *)
        echo "Error: DINOV2_PRETRAINED must be one of 1/0, true/false, yes/no, on/off. Got: $DINOV2_PRETRAINED" >&2
        exit 1
        ;;
esac

TOTAL_GPUS=$((GPUS_NUM * NNODES))
EFF_BATCH=$((BATCH_SIZE * ACCUM_STEPS * TOTAL_GPUS))

mkdir -p "$WORKDIR/logs/torchrun_${SLURM_JOB_ID:-0}" "$OUTPUT_DIR" "$CKPT_DIR"

if [ "$DATASET" = "LIDC" ] && [ ! -f "$DATA_ROOT/preprocessed/splits/split.csv" ]; then
    echo "Error: LIDC split file not found: $DATA_ROOT/preprocessed/splits/split.csv" >&2
    echo "Set DATA_ROOT=/path/to/LIDC-IDRI or fix the /data mount before running." >&2
    exit 1
fi

echo "============================================"
echo "  SSL Comparison under L2GSSL settings"
echo "============================================"
echo "Date           : $(date)"
echo "Dataset        : $DATASET"
echo "Data root      : $DATA_ROOT"
echo "Model          : $MODEL"
echo "Fold           : $FOLD"
echo "DINOv2 pretrain: ${DINOV2_PRETRAINED}"
echo "Projector dim  : $PROJECTOR_DIM"
echo "Projector norm : $NORM"
echo "Epochs         : $NUM_EPOCHS"
echo "Batch size     : $BATCH_SIZE x $ACCUM_STEPS x $TOTAL_GPUS = $EFF_BATCH effective"
echo "Output dir     : $OUTPUT_DIR"
echo "Checkpoint dir : $CKPT_DIR"
echo "============================================"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi || true
if command -v ping >/dev/null 2>&1; then
    ping -c 1 -W 2 "$MASTER_ADDR" || echo "WARNING: Cannot ping master node"
fi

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
        --data_root "$DATA_ROOT" \
        --proj_dim "$PROJECTOR_DIM" \
        --norm "$NORM" \
        "${DINO_PRETRAIN_ARGS[@]}" \
        "$@"
    echo "  [$METHOD_NAME] Completed. $(date)"
    echo "=========================================="
}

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

run_pretrain "VICReg-E2E" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method vicreg \
    --accum_steps "$ACCUM_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

run_pretrain "SimSiam" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method simsiam \
    --accum_steps "$ACCUM_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

run_pretrain "MoCo-v2" \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --ssl_method moco \
    --accum_steps "$ACCUM_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --path_root_output "$OUTPUT_DIR" \
    --checkpoint_dir "$CKPT_DIR"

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

echo ""
echo "============================================"
echo "  All 5 SSL methods completed. $(date)"
echo "  Results in: $OUTPUT_DIR"
echo "  Checkpoints in: $CKPT_DIR"
echo "============================================"
