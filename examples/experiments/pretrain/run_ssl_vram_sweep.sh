#!/bin/bash
# ============================================================
# MST SSL fixed-config pretraining sweep for DINOv2.
#
# Runs exactly the method/batch/accum/projector/norm combinations listed in
# run_fixed_configs(). There is no VRAM calibration or config selection.
# GPU peak is still parsed from each run log and written to summary.csv.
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
TOTAL_GPUS=$((GPUS_NUM * NNODES))

DATASET=${DATASET:-LIDC}
MODEL=${MODEL:-DinoV2ClassifierSlice}
FOLD=${FOLD:-0}
DATA_ROOT=${DATA_ROOT:-/work/ykmchen1003/LIDC-IDRI/}
METHODS=${METHODS:-"l2gssl vicreg simsiam mocov2"}

NUM_EPOCHS=${NUM_EPOCHS:-100}
PHASE1_EPOCHS=${PHASE1_EPOCHS:-30}
PHASE2_EPOCHS=${PHASE2_EPOCHS:-40}
DINOV2_PRETRAINED=${DINOV2_PRETRAINED:-0}
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}
PYTHON_BIN=${PYTHON_BIN:-python3}

OUTPUT_ROOT=${OUTPUT_ROOT:-./runs_ssl_vram_sweep}
CKPT_ROOT=${CKPT_ROOT:-./checkpoints_ssl_vram_sweep}
LOG_ROOT=${LOG_ROOT:-./logs/ssl_vram_sweep}
SUMMARY_CSV=${SUMMARY_CSV:-"$LOG_ROOT/summary.csv"}

case "${DINOV2_PRETRAINED,,}" in
    1|true|yes|y|on) DINO_PRETRAIN_ARGS=(--dinov2_pretrained) ;;
    0|false|no|n|off) DINO_PRETRAIN_ARGS=() ;;
    *)
        echo "Error: DINOV2_PRETRAINED must be one of 1/0, true/false, yes/no, on/off. Got: $DINOV2_PRETRAINED" >&2
        exit 1
        ;;
esac

mkdir -p "$WORKDIR/logs/torchrun_${SLURM_JOB_ID:-0}" "$OUTPUT_ROOT" "$CKPT_ROOT" "$LOG_ROOT"

if [ "$DRY_RUN" != "1" ] && [ "$DATASET" = "LIDC" ] && [ ! -f "$DATA_ROOT/preprocessed/splits/split.csv" ]; then
    echo "Error: LIDC split file not found: $DATA_ROOT/preprocessed/splits/split.csv" >&2
    echo "Set DATA_ROOT=/path/to/LIDC-IDRI or fix the data mount before running." >&2
    exit 1
fi

echo "method,config_id,status,batch_size,accum_steps,effective_batch,projector_dim,norm,num_epochs,gpu_peak_mb_max,gpu_peak_gb_max,gpu_peak_gb_last,run_dir,checkpoint_dir,log_path,exit_code" > "$SUMMARY_CSV"

echo "============================================"
echo "  MST SSL Fixed-Config Sweep"
echo "============================================"
echo "Date            : $(date)"
echo "Workdir         : $WORKDIR"
echo "Entrypoint      : $PRETRAIN_ENTRYPOINT"
echo "Dataset         : $DATASET"
echo "Data root       : $DATA_ROOT"
echo "Model           : $MODEL"
echo "Fold            : $FOLD"
echo "Methods         : $METHODS"
echo "DINOv2 pretrain : $DINOV2_PRETRAINED"
echo "Epochs          : $NUM_EPOCHS"
echo "L2G phases      : phase1=$PHASE1_EPOCHS phase2=$PHASE2_EPOCHS phase3=$((NUM_EPOCHS - PHASE1_EPOCHS - PHASE2_EPOCHS))"
echo "Output root     : $OUTPUT_ROOT"
echo "Checkpoint root : $CKPT_ROOT"
echo "Log root        : $LOG_ROOT"
echo "Summary CSV     : $SUMMARY_CSV"
echo "Dry run         : $DRY_RUN"
echo "Skip existing   : $SKIP_EXISTING"
echo "============================================"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi || true

method_args() {
    local method="$1"
    case "$method" in
        l2gssl)
            echo "--ssl_method vicreg --two_steps --phase1_epochs $PHASE1_EPOCHS --phase2_epochs $PHASE2_EPOCHS"
            ;;
        vicreg)
            echo "--ssl_method vicreg"
            ;;
        simsiam)
            echo "--ssl_method simsiam"
            ;;
        mocov2|moco)
            echo "--ssl_method moco"
            ;;
        *)
            echo "Error: unknown method '$method'. Use: l2gssl vicreg simsiam mocov2" >&2
            return 1
            ;;
    esac
}

method_is_enabled() {
    local target="$1"
    local method
    for method in $METHODS; do
        if [ "$method" = "$target" ] || { [ "$target" = "mocov2" ] && [ "$method" = "moco" ]; }; then
            return 0
        fi
    done
    return 1
}

checkpoint_basename() {
    local method="$1"
    case "$method" in
        l2gssl)
            echo "vicreg_twosteps_fold${FOLD}"
            ;;
        vicreg)
            echo "vicreg_fold${FOLD}"
            ;;
        simsiam)
            echo "simsiam_fold${FOLD}"
            ;;
        mocov2|moco)
            echo "moco_fold${FOLD}"
            ;;
        *)
            echo "Error: unknown method '$method'. Use: l2gssl vicreg simsiam mocov2" >&2
            return 1
            ;;
    esac
}

parse_gpu_peak() {
    local log_path="$1"
    if [ ! -f "$log_path" ]; then
        echo ",,"
        return
    fi

    "$PYTHON_BIN" - "$log_path" <<'PY_PARSE_GPU'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="ignore")
matches = re.findall(r"GPU Peak:\s*([0-9.]+)\s*MB\s*\(([0-9.]+)\s*GB\)", text)
if not matches:
    print(",,")
    raise SystemExit

mb_vals = [float(mb) for mb, _ in matches]
gb_vals = [float(gb) for _, gb in matches]
print(f"{max(mb_vals):.0f},{max(gb_vals):.2f},{gb_vals[-1]:.2f}")
PY_PARSE_GPU
}

build_command() {
    local method="$1"
    local batch_size="$2"
    local accum_steps="$3"
    local projector_dim="$4"
    local norm="$5"
    local run_dir="$6"
    local ckpt_dir="$7"
    local args_str
    args_str=$(method_args "$method")
    # shellcheck disable=SC2206
    local ssl_args=($args_str)

    CMD=(
        torchrun
        --tee 3
        --redirects 3
        --log-dir "$WORKDIR/logs/torchrun_${SLURM_JOB_ID:-0}"
        --nproc_per_node="$GPUS_NUM"
        --nnodes="$NNODES"
        --node_rank="$NODE_RANK"
        --master_addr="$MASTER_ADDR"
        --master_port="$MASTER_PORT"
        "$PRETRAIN_ENTRYPOINT"
        --dataset "$DATASET"
        --model "$MODEL"
        --fold "$FOLD"
        --data_root "$DATA_ROOT"
        --batch_size "$batch_size"
        --accum_steps "$accum_steps"
        --num_epochs "$NUM_EPOCHS"
        --proj_dim "$projector_dim"
        --norm "$norm"
        --path_root_output "$run_dir"
        --checkpoint_dir "$ckpt_dir"
        "${DINO_PRETRAIN_ARGS[@]}"
        "${ssl_args[@]}"
    )
}

append_summary() {
    local method="$1"
    local config_id="$2"
    local status="$3"
    local batch_size="$4"
    local accum_steps="$5"
    local effective_batch="$6"
    local projector_dim="$7"
    local norm="$8"
    local run_dir="$9"
    local ckpt_dir="${10}"
    local log_path="${11}"
    local exit_code="${12}"

    local peaks
    peaks=$(parse_gpu_peak "$log_path")
    echo "$method,$config_id,$status,$batch_size,$accum_steps,$effective_batch,$projector_dim,$norm,$NUM_EPOCHS,$peaks,$run_dir,$ckpt_dir,$log_path,$exit_code" >> "$SUMMARY_CSV"
}

run_one() {
    local method="$1"
    local batch_size="$2"
    local accum_steps="$3"
    local projector_dim="$4"
    local norm="$5"

    if ! method_is_enabled "$method"; then
        echo "  [$method][bs${batch_size}_acc${accum_steps}] Skipped by METHODS=$METHODS"
        return 0
    fi

    local effective_batch=$((batch_size * accum_steps * TOTAL_GPUS))
    local config_id="bs${batch_size}_acc${accum_steps}_proj${projector_dim}_${norm}"
    local run_dir="$OUTPUT_ROOT/fixed_configs/$method/$config_id"
    local ckpt_dir="$CKPT_ROOT/fixed_configs/$method/$config_id"
    local log_path="$LOG_ROOT/fixed_configs/${method}_${config_id}.log"
    local ckpt_base
    ckpt_base=$(checkpoint_basename "$method")
    local expected_ckpt="$ckpt_dir/pretrain_${ckpt_base}.pth"
    local status="success"
    local exit_code=0

    mkdir -p "$run_dir" "$ckpt_dir" "$(dirname "$log_path")"

    if [ "$SKIP_EXISTING" = "1" ] && [ -f "$expected_ckpt" ]; then
        echo ""
        echo "=========================================="
        echo "  [$method][$config_id] Skipping existing checkpoint"
        echo "  checkpoint=$expected_ckpt"
        echo "=========================================="
        append_summary "$method" "$config_id" "skipped_existing" "$batch_size" "$accum_steps" "$effective_batch" "$projector_dim" "$norm" "$run_dir" "$ckpt_dir" "$log_path" "0"
        return 0
    fi

    build_command "$method" "$batch_size" "$accum_steps" "$projector_dim" "$norm" "$run_dir" "$ckpt_dir"

    echo ""
    echo "=========================================="
    echo "  [$method][$config_id] Starting"
    echo "  batch=$batch_size accum=$accum_steps effective=$effective_batch epochs=$NUM_EPOCHS"
    echo "  projector_dim=$projector_dim norm=$norm"
    echo "  run_dir=$run_dir"
    echo "  ckpt_dir=$ckpt_dir"
    echo "  expected_ckpt=$expected_ckpt"
    echo "  log=$log_path"
    echo "=========================================="

    if [ "$DRY_RUN" = "1" ]; then
        printf 'DRY_RUN:'
        printf ' %q' "${CMD[@]}"
        printf '\n'
        status="dry_run"
        exit_code=0
    else
        set +e
        "${CMD[@]}" 2>&1 | tee "$log_path"
        exit_code=${PIPESTATUS[0]}
        set -e
        if [ "$exit_code" -eq 0 ]; then
            status="success"
            echo "  [$method][$config_id] Completed successfully. $(date)"
        else
            status="failed"
            echo "  [$method][$config_id] Failed with exit code $exit_code. Continuing. $(date)" >&2
        fi
    fi

    append_summary "$method" "$config_id" "$status" "$batch_size" "$accum_steps" "$effective_batch" "$projector_dim" "$norm" "$run_dir" "$ckpt_dir" "$log_path" "$exit_code"
    echo "=========================================="
}

run_fixed_configs() {
    # method batch_size accum_steps projector_dim norm
    run_one l2gssl 2 2 4096 ln
    run_one l2gssl 4 2 4096 ln


    run_one vicreg 2 1 4096 ln
    run_one vicreg 2 2 4096 ln
    run_one vicreg 4 2 4096 ln


    run_one simsiam 2 1 4096 ln
    run_one simsiam 2 2 4096 ln
    run_one simsiam 4 2 4096 ln


    run_one mocov2 2 2 4096 ln
    run_one mocov2 4 2 4096 ln
    run_one mocov2 8 4 4096 ln

    run_one l2gssl 8 2 4096 ln
    run_one l2gssl 16 2 4096 ln
    run_one vicreg 8 2 4096 ln
    run_one simsiam 8 2 4096 ln
    run_one mocov2 8 2 4096 ln
}

run_fixed_configs

echo ""
echo "============================================"
echo "  Fixed-config sweep completed. $(date)"
echo "  Summary: $SUMMARY_CSV"
echo "============================================"
