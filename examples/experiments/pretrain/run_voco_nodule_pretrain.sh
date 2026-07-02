#!/bin/bash
# ============================================================
# Single-config VoCo-inspired LIDC nodule-crop pretraining.
#
# Runs scripts/main_voco.py once with environment-configurable
# hyperparameters that affect GPU peak, then parses GPU Peak from
# the log and appends a summary row. Set RUN_MONAI_VARIANTS=1 to run
# the same config twice: scratch (monai0) and MONAI-pretrained (monai1).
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
MASTER_PORT=${MASTER_PORT:-9537}

DATA_ROOT=${DATA_ROOT:-/work/ykmchen1003/LIDC-IDRI/}
FOLD=${FOLD:-0}
SPLIT_CSV=${SPLIT_CSV:-}
LIMIT_SERIES=${LIMIT_SERIES:-}

BATCH_SIZE=${BATCH_SIZE:-2}
SW_BATCH_SIZE=${SW_BATCH_SIZE:-2}
PROJECTION_DIM=${PROJECTION_DIM:-2048}
FEATURE_SIZE=${FEATURE_SIZE:-48}
MODEL_CROP_SIZE=${MODEL_CROP_SIZE:-64,64,64}
NODULE_SIZE=${NODULE_SIZE:-224,224,32}
GRID_SIZE=${GRID_SIZE:-4}
CROP_SIZE=${CROP_SIZE:-56,56,32}
MAX_STEPS=${MAX_STEPS:-250000}
MAX_STEPS_MODE=${MAX_STEPS_MODE:-epoch_equivalent}
EQUIV_EPOCHS=${EQUIV_EPOCHS:-100}
PRETRAIN_NODULE_COUNT=${PRETRAIN_NODULE_COUNT:-}
WARMUP_STEPS=${WARMUP_STEPS:-5000}
LR=${LR:-1e-4}
WORKERS=${WORKERS:-4}
AMP=${AMP:-1}
USE_CHECKPOINT=${USE_CHECKPOINT:-1}
MONAI_SWINUNETR_PRETRAINED=${MONAI_SWINUNETR_PRETRAINED:-0}
MONAI_SWINUNETR_CKPT=${MONAI_SWINUNETR_CKPT:-./pretrained_models/model_swinvit.pt}
RUN_MONAI_VARIANTS=${RUN_MONAI_VARIANTS:-0}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
LOG_INTERVAL=${LOG_INTERVAL:-20}

DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}
PYTHON_BIN=${PYTHON_BIN:-python3}

OUTPUT_ROOT=${OUTPUT_ROOT:-./runs_voco_nodule_pretrain}
CKPT_ROOT=${CKPT_ROOT:-./pretrained_checkpoints/voco_nodule_lidc}
LOG_ROOT=${LOG_ROOT:-./logs/voco_nodule_pretrain}
SUMMARY_CSV=${SUMMARY_CSV:-"$LOG_ROOT/summary.csv"}

case "${RUN_MONAI_VARIANTS,,}" in
    1|true|yes|y|on)
        echo "RUN_MONAI_VARIANTS=1: running scratch (monai0) and MONAI-pretrained (monai1) variants."
        OVERALL_EXIT=0
        for MONAI_VARIANT in 0 1; do
            echo "============================================"
            echo "  VoCo MONAI variant: monai${MONAI_VARIANT}"
            echo "============================================"
            set +e
            RUN_MONAI_VARIANTS=0 MONAI_SWINUNETR_PRETRAINED="$MONAI_VARIANT" bash "$0"
            VARIANT_EXIT=$?
            set -e
            if [ "$VARIANT_EXIT" -ne 0 ]; then
                OVERALL_EXIT=$VARIANT_EXIT
                echo "VoCo MONAI variant monai${MONAI_VARIANT} failed with exit code $VARIANT_EXIT" >&2
            fi
        done
        exit "$OVERALL_EXIT"
        ;;
    0|false|no|n|off)
        ;;
    *)
        echo "Error: RUN_MONAI_VARIANTS must be one of 1/0, true/false, yes/no, on/off. Got: $RUN_MONAI_VARIANTS" >&2
        exit 1
        ;;
esac

case "${AMP,,}" in
    1|true|yes|y|on) AMP_ARGS=(--amp) ;;
    0|false|no|n|off) AMP_ARGS=(--no-amp) ;;
    *)
        echo "Error: AMP must be one of 1/0, true/false, yes/no, on/off. Got: $AMP" >&2
        exit 1
        ;;
esac

case "${USE_CHECKPOINT,,}" in
    1|true|yes|y|on) CHECKPOINT_ARGS=(--use_checkpoint) ;;
    0|false|no|n|off) CHECKPOINT_ARGS=(--no-use_checkpoint) ;;
    *)
        echo "Error: USE_CHECKPOINT must be one of 1/0, true/false, yes/no, on/off. Got: $USE_CHECKPOINT" >&2
        exit 1
        ;;
esac

case "${MONAI_SWINUNETR_PRETRAINED,,}" in
    1|true|yes|y|on)
        MONAI_PRETRAINED_VALUE=1
        MONAI_ARGS=(--monai_swinunetr_pretrained --monai_swinunetr_ckpt "$MONAI_SWINUNETR_CKPT")
        ;;
    0|false|no|n|off)
        MONAI_PRETRAINED_VALUE=0
        MONAI_ARGS=()
        ;;
    *)
        echo "Error: MONAI_SWINUNETR_PRETRAINED must be one of 1/0, true/false, yes/no, on/off. Got: $MONAI_SWINUNETR_PRETRAINED" >&2
        exit 1
        ;;
esac

if [ "$DRY_RUN" != "1" ] && [ "$MONAI_PRETRAINED_VALUE" = "1" ] && [ ! -f "$MONAI_SWINUNETR_CKPT" ]; then
    echo "Error: MONAI SwinUNETR checkpoint does not exist: $MONAI_SWINUNETR_CKPT" >&2
    echo "Download example:" >&2
    echo "  mkdir -p ./pretrained_models" >&2
    echo "  wget -O ./pretrained_models/model_swinvit.pt https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt" >&2
    exit 1
fi

if [ "$DRY_RUN" != "1" ] && [ ! -f "$DATA_ROOT/preprocessed/splits/split.csv" ] && [ -z "$SPLIT_CSV" ]; then
    echo "Error: LIDC split file not found: $DATA_ROOT/preprocessed/splits/split.csv" >&2
    echo "Set DATA_ROOT=/path/to/LIDC-IDRI or SPLIT_CSV=/path/to/split.csv before running." >&2
    exit 1
fi

COUNT_SPLIT_CSV="${SPLIT_CSV:-$DATA_ROOT/preprocessed/splits/split.csv}"
EFFECTIVE_GLOBAL_BATCH=$((BATCH_SIZE * GPUS_NUM))
if [ "$EFFECTIVE_GLOBAL_BATCH" -le 0 ]; then
    echo "Error: effective global batch must be positive. BATCH_SIZE=$BATCH_SIZE GPUS_NUM=$GPUS_NUM" >&2
    exit 1
fi

count_pretrain_nodules() {
    local split_csv="$1"
    local fold="$2"
    local limit_series="$3"
    "$PYTHON_BIN" - "$split_csv" "$fold" "$limit_series" <<'PY_COUNT_NODULES'
import csv
import sys
from pathlib import Path

split_csv = Path(sys.argv[1])
fold = int(sys.argv[2])
limit_arg = sys.argv[3]
if not split_csv.is_file():
    raise FileNotFoundError(f"Split CSV not found: {split_csv}")
with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames is None:
        raise ValueError(f"Split CSV has no header: {split_csv}")
    required = {"Fold", "Split"}
    missing = required.difference(reader.fieldnames)
    if missing:
        raise KeyError(f"Split CSV missing columns: {sorted(missing)}")
    count = 0
    for row in reader:
        try:
            row_fold = int(float(str(row.get("Fold", "")).strip()))
        except ValueError:
            continue
        split = str(row.get("Split", "")).strip()
        if row_fold == fold and split != "test":
            count += 1
if limit_arg:
    count = min(count, int(limit_arg))
print(count)
PY_COUNT_NODULES
}

case "${MAX_STEPS_MODE,,}" in
    epoch_equivalent)
        if [ -z "$PRETRAIN_NODULE_COUNT" ]; then
            PRETRAIN_NODULE_COUNT="$(count_pretrain_nodules "$COUNT_SPLIT_CSV" "$FOLD" "$LIMIT_SERIES")"
        fi
        if [ "$PRETRAIN_NODULE_COUNT" -le 0 ]; then
            echo "Error: PRETRAIN_NODULE_COUNT must be positive. Got: $PRETRAIN_NODULE_COUNT" >&2
            exit 1
        fi
        MAX_STEPS="$("$PYTHON_BIN" - "$PRETRAIN_NODULE_COUNT" "$EQUIV_EPOCHS" "$EFFECTIVE_GLOBAL_BATCH" <<'PY_CALC_STEPS'
import math
import sys
n = int(float(sys.argv[1]))
epochs = float(sys.argv[2])
eff_batch = int(float(sys.argv[3]))
print(int(math.ceil(n * epochs / eff_batch)))
PY_CALC_STEPS
)"
        ;;
    fixed)
        if [ -z "$PRETRAIN_NODULE_COUNT" ] && [ -f "$COUNT_SPLIT_CSV" ]; then
            PRETRAIN_NODULE_COUNT="$(count_pretrain_nodules "$COUNT_SPLIT_CSV" "$FOLD" "$LIMIT_SERIES")"
        fi
        PRETRAIN_NODULE_COUNT=${PRETRAIN_NODULE_COUNT:-NA}
        ;;
    *)
        echo "Error: MAX_STEPS_MODE must be 'epoch_equivalent' or 'fixed'. Got: $MAX_STEPS_MODE" >&2
        exit 1
        ;;
esac

sanitize() {
    echo "$1" | tr ',/' '__'
}

MODEL_CROP_TAG=$(sanitize "$MODEL_CROP_SIZE")
CONFIG_ID="bs${BATCH_SIZE}_sw${SW_BATCH_SIZE}_proj${PROJECTION_DIM}_feat${FEATURE_SIZE}_crop${MODEL_CROP_TAG}_ckpt${USE_CHECKPOINT}_amp${AMP}_monai${MONAI_PRETRAINED_VALUE}"
RUN_DIR="$OUTPUT_ROOT/$CONFIG_ID"
CKPT_DIR="$CKPT_ROOT/$CONFIG_ID"
LOG_PATH="$LOG_ROOT/${CONFIG_ID}.log"
EXPECTED_FINAL="$CKPT_DIR/model_final_epoch.pt"
EXPECTED_BACKBONE="$CKPT_DIR/pretrain_voco_original_fold${FOLD}_swin_backbone.pth"

mkdir -p "$RUN_DIR" "$CKPT_DIR" "$LOG_ROOT" "$WORKDIR/logs/torchrun_${SLURM_JOB_ID:-0}"

SUMMARY_HEADER="config_id,status,batch_size,sw_batch_size,projection_dim,feature_size,nodule_size,grid_size,crop_size,model_crop_size,amp,use_checkpoint,monai_swinunetr_pretrained,monai_swinunetr_ckpt,max_steps_mode,equiv_epochs,pretrain_nodule_count,effective_global_batch,max_steps,gpu_peak_mb_max,gpu_peak_gb_max,gpu_peak_gb_last,checkpoint_dir,log_path,exit_code"
if [ -f "$SUMMARY_CSV" ]; then
    EXISTING_HEADER="$(head -n 1 "$SUMMARY_CSV")"
    if [ "$EXISTING_HEADER" != "$SUMMARY_HEADER" ]; then
        SUMMARY_CSV="${SUMMARY_CSV%.csv}_v2.csv"
        echo "Warning: existing summary header is incompatible; using $SUMMARY_CSV" >&2
    fi
fi
if [ ! -f "$SUMMARY_CSV" ]; then
    echo "$SUMMARY_HEADER" > "$SUMMARY_CSV"
fi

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

csv_field() {
    local value="$1"
    value=${value//\"/\"\"}
    printf '"%s"' "$value"
}

append_summary() {
    local status="$1"
    local exit_code="$2"
    local peaks
    peaks=$(parse_gpu_peak "$LOG_PATH")
    {
        csv_field "$CONFIG_ID"; printf ','
        csv_field "$status"; printf ','
        printf '%s,%s,%s,%s,' "$BATCH_SIZE" "$SW_BATCH_SIZE" "$PROJECTION_DIM" "$FEATURE_SIZE"
        csv_field "$NODULE_SIZE"; printf ','
        printf '%s,' "$GRID_SIZE"
        csv_field "$CROP_SIZE"; printf ','
        csv_field "$MODEL_CROP_SIZE"; printf ','
        printf '%s,%s,%s,' "$AMP" "$USE_CHECKPOINT" "$MONAI_PRETRAINED_VALUE"
        csv_field "$MONAI_SWINUNETR_CKPT"; printf ','
        csv_field "$MAX_STEPS_MODE"; printf ','
        printf '%s,%s,%s,%s,%s,' "$EQUIV_EPOCHS" "$PRETRAIN_NODULE_COUNT" "$EFFECTIVE_GLOBAL_BATCH" "$MAX_STEPS" "$peaks"
        csv_field "$CKPT_DIR"; printf ','
        csv_field "$LOG_PATH"; printf ','
        printf '%s\n' "$exit_code"
    } >> "$SUMMARY_CSV"
}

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
    "$VOCO_ENTRYPOINT"
    --data_root "$DATA_ROOT"
    --checkpoint_dir "$CKPT_DIR"
    --fold "$FOLD"
    --batch_size "$BATCH_SIZE"
    --sw_batch_size "$SW_BATCH_SIZE"
    --projection_dim "$PROJECTION_DIM"
    --feature_size "$FEATURE_SIZE"
    --model_crop_size "$MODEL_CROP_SIZE"
    --nodule_size "$NODULE_SIZE"
    --grid_size "$GRID_SIZE"
    --crop_size "$CROP_SIZE"
    --max_steps "$MAX_STEPS"
    --warmup_steps "$WARMUP_STEPS"
    --lr "$LR"
    --workers "$WORKERS"
    --save_interval "$SAVE_INTERVAL"
    --log_interval "$LOG_INTERVAL"
    "${AMP_ARGS[@]}"
    "${CHECKPOINT_ARGS[@]}"
    "${MONAI_ARGS[@]}"
)

if [ -n "$SPLIT_CSV" ]; then
    CMD+=(--split_csv "$SPLIT_CSV")
fi
if [ -n "$LIMIT_SERIES" ]; then
    CMD+=(--limit_series "$LIMIT_SERIES")
fi

echo "============================================"
echo "  VoCo Nodule-Crop Single Pretrain"
echo "============================================"
echo "Date            : $(date)"
echo "Workdir         : $WORKDIR"
echo "Entrypoint      : $VOCO_ENTRYPOINT"
echo "Data root       : $DATA_ROOT"
echo "Fold            : $FOLD"
echo "Batch/sw        : $BATCH_SIZE/$SW_BATCH_SIZE"
echo "Projection dim  : $PROJECTION_DIM"
echo "Feature size    : $FEATURE_SIZE"
echo "Nodule/grid     : $NODULE_SIZE / ${GRID_SIZE}x${GRID_SIZE}x1"
echo "Crop/model crop : $CROP_SIZE -> $MODEL_CROP_SIZE"
echo "AMP/checkpoint  : $AMP/$USE_CHECKPOINT"
echo "MONAI pretrained: $MONAI_PRETRAINED_VALUE"
echo "MONAI ckpt      : $MONAI_SWINUNETR_CKPT"
echo "Run both MONAI variants: $RUN_MONAI_VARIANTS"
echo "Max steps mode  : $MAX_STEPS_MODE"
echo "Equiv epochs    : $EQUIV_EPOCHS"
echo "Pretrain nodules: $PRETRAIN_NODULE_COUNT"
echo "Effective batch : $EFFECTIVE_GLOBAL_BATCH"
echo "Max steps       : $MAX_STEPS"
echo "Run dir         : $RUN_DIR"
echo "Checkpoint dir  : $CKPT_DIR"
echo "Log path        : $LOG_PATH"
echo "Summary CSV     : $SUMMARY_CSV"
echo "Dry run         : $DRY_RUN"
echo "Skip existing   : $SKIP_EXISTING"
echo "============================================"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi || true

if [ "$SKIP_EXISTING" = "1" ] && { [ -f "$EXPECTED_FINAL" ] || [ -f "$EXPECTED_BACKBONE" ]; }; then
    echo "Skipping existing VoCo checkpoint:"
    echo "  final   : $EXPECTED_FINAL"
    echo "  backbone: $EXPECTED_BACKBONE"
    append_summary "skipped_existing" "0"
    exit 0
fi

if [ "$DRY_RUN" = "1" ]; then
    printf 'DRY_RUN:'
    printf ' %q' "${CMD[@]}"
    printf '\n'
    append_summary "dry_run" "0"
    exit 0
fi

set +e
"${CMD[@]}" 2>&1 | tee "$LOG_PATH"
EXIT_CODE=${PIPESTATUS[0]}
set -e

if [ "$EXIT_CODE" -eq 0 ]; then
    STATUS="success"
    echo "VoCo nodule-crop pretraining completed successfully. $(date)"
else
    STATUS="failed"
    echo "VoCo nodule-crop pretraining failed with exit code $EXIT_CODE. $(date)" >&2
fi

append_summary "$STATUS" "$EXIT_CODE"

echo "============================================"
echo "  VoCo run finished"
echo "  Status : $STATUS"
echo "  Summary: $SUMMARY_CSV"
echo "============================================"
exit "$EXIT_CODE"
