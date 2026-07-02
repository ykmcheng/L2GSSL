#!/bin/bash
# ============================================================
# HPC Linear Probe for BN regular-accum L2GSSL-setting checkpoints
#
# Follows hybrid_vit/run_l2gssl_settings_linear_probe_hpc.sh style:
# repo-root discovery, HPC-friendly logging, skip-existing, dry-run,
# and aggregate_results at the end.
#
# Expected pretrained checkpoints:
#   checkpoints_l2gssl_setting_bn_regular_accum/pretrain_${method}_fold${FOLD}.pth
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
export WANDB_MODE=${WANDB_MODE:-offline}

DATASET=${DATASET:-LIDC}
MODEL=${MODEL:-DinoV2ClassifierSlice}
FOLD=${FOLD:-0}
# main_train.py currently uses LIDC_Dataset3D.PATH_ROOT (/data/LIDC-IDRI/) and
# does not expose --data_root. Keep this as a mount sanity check for HPC jobs.
LIDC_PATH_ROOT=${LIDC_PATH_ROOT:-/data/LIDC-IDRI}

CKPT_DIR=${CKPT_DIR:-./checkpoints_l2gssl_setting_bn_regular_accum}
LP_OUTPUT=${LP_OUTPUT:-./runs_linear_probe_l2gssl_setting_bn_regular_accum}
EVAL_OUTPUT=${EVAL_OUTPUT:-./eval_linear_probe_l2gssl_setting_bn_regular_accum}
LOG_ROOT=${LOG_ROOT:-./logs/linear_probe_l2gssl_setting_bn_regular_accum}
AGG_OUTPUT=${AGG_OUTPUT:-"$EVAL_OUTPUT/summary_linear_probe_fold${FOLD}"}

METHODS=${METHODS:-"vicreg_twosteps vicreg simsiam moco"}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-50}
PATIENCE=${PATIENCE:-50}
MIN_DELTA=${MIN_DELTA:-1e-4}
LABEL_FRACTION=${LABEL_FRACTION:-1.0}
LABEL_SMOOTHING=${LABEL_SMOOTHING:-0.0}
BENCHMARK=${BENCHMARK:-AUC_ROC}
HEAD_TYPE=${HEAD_TYPE:-linear}
SLICE_FUSION=${SLICE_FUSION:-transformer}
BATCH_SIZE=${BATCH_SIZE:-2}
ACCUM_STEPS=${ACCUM_STEPS:-1}
WORKERS=${WORKERS:-8}
FREEZE_MODE=${FREEZE_MODE:-backbone}
USE_TTA=${USE_TTA:-1}
DINOV2_PRETRAINED_CONTAINER=${DINOV2_PRETRAINED_CONTAINER:-1}
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}
AGGREGATE_RESULTS=${AGGREGATE_RESULTS:-1}

is_truthy() {
    case "${1,,}" in
        1|true|yes|y|on) return 0 ;;
        *) return 1 ;;
    esac
}

run_cmd() {
    if is_truthy "$DRY_RUN"; then
        printf 'DRY_RUN:'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

find_latest_run() {
    local root="$1"
    if [ ! -d "$root/$DATASET" ]; then
        echo ""
        return 0
    fi
    find "$root/$DATASET" -maxdepth 1 -mindepth 1 -type d -name "${MODEL}_*" -printf '%T@ %p\n' 2>/dev/null \
        | sort -n \
        | tail -1 \
        | cut -d' ' -f2-
}

mkdir -p "$LP_OUTPUT" "$EVAL_OUTPUT" "$LOG_ROOT"

if [ ! -d "$CKPT_DIR" ]; then
    echo "Error: checkpoint directory does not exist: $CKPT_DIR" >&2
    exit 1
fi

if ! is_truthy "$DRY_RUN" && [ "$DATASET" = "LIDC" ] && [ ! -f "$LIDC_PATH_ROOT/preprocessed/splits/split.csv" ]; then
    echo "Error: LIDC split file not found: $LIDC_PATH_ROOT/preprocessed/splits/split.csv" >&2
    echo "main_train.py currently uses /data/LIDC-IDRI by default." >&2
    echo "Set LIDC_PATH_ROOT to the mounted dataset path for this check, and make sure /data/LIDC-IDRI is available to Python." >&2
    exit 1
fi

for METHOD in $METHODS; do
    CKPT_PATH="$CKPT_DIR/pretrain_${METHOD}_fold${FOLD}.pth"
    if [ ! -f "$CKPT_PATH" ]; then
        echo "Error: missing checkpoint for method=$METHOD fold=$FOLD: $CKPT_PATH" >&2
        echo "Expected naming: pretrain_${METHOD}_fold${FOLD}.pth" >&2
        exit 1
    fi
done

echo "============================================================"
echo "  MST Linear Probe: BN regular-accum L2GSSL-setting checkpoints"
echo "============================================================"
echo "Date           : $(date)"
echo "Workdir        : $WORKDIR"
echo "Dataset        : $DATASET"
echo "Model          : $MODEL"
echo "Fold           : $FOLD"
echo "LIDC path check: $LIDC_PATH_ROOT"
echo "Checkpoint dir : $CKPT_DIR"
echo "Methods        : $METHODS"
echo "Seeds          : $SEEDS"
echo "Freeze mode    : $FREEZE_MODE"
echo "Head/Fusion    : $HEAD_TYPE / $SLICE_FUSION"
echo "Label fraction : $LABEL_FRACTION"
echo "Epochs         : $EPOCHS"
echo "Patience       : $PATIENCE"
echo "Benchmark      : $BENCHMARK"
echo "Batch/Accum    : $BATCH_SIZE / $ACCUM_STEPS"
echo "Workers        : $WORKERS"
echo "DINO container : $DINOV2_PRETRAINED_CONTAINER"
echo "Use TTA        : $USE_TTA"
echo "LP output      : $LP_OUTPUT"
echo "Eval output    : $EVAL_OUTPUT"
echo "Log root       : $LOG_ROOT"
echo "Skip existing  : $SKIP_EXISTING"
echo "Dry run        : $DRY_RUN"
echo "Aggregate      : $AGGREGATE_RESULTS"
echo "Aggregate out  : $AGG_OUTPUT"
echo "============================================================"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi || true

for METHOD in $METHODS; do
    CKPT_PATH="$CKPT_DIR/pretrain_${METHOD}_fold${FOLD}.pth"

    echo ""
    echo "============================================================"
    echo "Method     : $METHOD"
    echo "Checkpoint : $CKPT_PATH"
    echo "============================================================"

    for SEED in $SEEDS; do
        RUN_TAG="${METHOD}_linear_fold${FOLD}_seed${SEED}"
        LP_ROOT="$LP_OUTPUT/$METHOD/fold_${FOLD}/seed_${SEED}"
        EVAL_DIR="$EVAL_OUTPUT/$METHOD/fold_${FOLD}/seed_${SEED}"
        TRAIN_LOG="$LOG_ROOT/${RUN_TAG}.train.log"
        EVAL_LOG="$LOG_ROOT/${RUN_TAG}.eval.log"
        RUN_CONFIG_MARKER="linear_probe_bn_regular_accum.method=${METHOD}.fold=${FOLD}.seed=${SEED}.ckpt=$(basename "$CKPT_PATH").freeze=${FREEZE_MODE}.head=${HEAD_TYPE}.fusion=${SLICE_FUSION}.label_fraction=${LABEL_FRACTION}.dino_container=${DINOV2_PRETRAINED_CONTAINER}.epochs=${EPOCHS}"

        echo ""
        echo ">>> [$RUN_TAG] Linear probe"
        echo "    out =$LP_ROOT"
        echo "    eval=$EVAL_DIR"

        LATEST_RUN="$(find_latest_run "$LP_ROOT")"
        if is_truthy "$SKIP_EXISTING" \
            && [ -n "$LATEST_RUN" ] \
            && [ -f "$LATEST_RUN/best_checkpoint.json" ] \
            && [ -f "$LATEST_RUN/run_config_marker.txt" ] \
            && grep -Fxq "$RUN_CONFIG_MARKER" "$LATEST_RUN/run_config_marker.txt"; then
            echo "    [OK] Existing matching linear probe found, skipping train: $LATEST_RUN"
        else
            if [ -n "$LATEST_RUN" ] && [ -f "$LATEST_RUN/best_checkpoint.json" ]; then
                echo "    [INFO] Existing run missing/mismatched config marker, retraining: $LATEST_RUN"
            fi

            TRAIN_CMD=(
                python scripts/main_train.py
                --dataset "$DATASET"
                --model "$MODEL"
                --init_backbone_ckpt "$CKPT_PATH"
                --freeze_mode "$FREEZE_MODE"
                --label_fraction "$LABEL_FRACTION"
                --label_seed "$SEED"
                --label_smoothing "$LABEL_SMOOTHING"
                --fold "$FOLD"
                --epochs "$EPOCHS"
                --based_benchmark "$BENCHMARK"
                --path_root_output "$LP_ROOT"
                --patience "$PATIENCE"
                --min_delta "$MIN_DELTA"
                --head_type "$HEAD_TYPE"
                --slice_fusion "$SLICE_FUSION"
                --batch_size "$BATCH_SIZE"
                --accum_steps "$ACCUM_STEPS"
                --workers "$WORKERS"
            )
            if is_truthy "$DINOV2_PRETRAINED_CONTAINER"; then
                TRAIN_CMD+=(--dinov2_pretrained_container)
            fi

            if is_truthy "$DRY_RUN"; then
                run_cmd "${TRAIN_CMD[@]}"
            else
                "${TRAIN_CMD[@]}" 2>&1 | tee "$TRAIN_LOG"
            fi

            LATEST_RUN="$(find_latest_run "$LP_ROOT")"
            if [ -n "$LATEST_RUN" ] && ! is_truthy "$DRY_RUN"; then
                printf '%s\n' "$RUN_CONFIG_MARKER" > "$LATEST_RUN/run_config_marker.txt"
            fi
        fi

        if [ -z "$LATEST_RUN" ]; then
            if is_truthy "$DRY_RUN"; then
                RUN_FOLDER_NAME="$DATASET/${MODEL}_${SLICE_FUSION}_${HEAD_TYPE}_DRY_RUN"
            else
                echo "    WARNING: No run folder found after training, skipping eval" >&2
                continue
            fi
        else
            RUN_FOLDER_NAME="$(echo "$LATEST_RUN" | sed "s|${LP_ROOT}/||")"
        fi

        mkdir -p "$EVAL_DIR"
        PREDICT_CMD=(
            python scripts/main_predict.py
            --run_dir "$LP_ROOT"
            --run_folder "$RUN_FOLDER_NAME"
            --output_dir "$EVAL_DIR"
            --fold "$FOLD"
        )
        if is_truthy "$USE_TTA"; then
            PREDICT_CMD+=(--use_tta)
        fi

        echo ">>> [$RUN_TAG] Evaluating"
        if is_truthy "$DRY_RUN"; then
            run_cmd "${PREDICT_CMD[@]}"
        else
            "${PREDICT_CMD[@]}" 2>&1 | tee "$EVAL_LOG"
        fi

        echo ">>> [$RUN_TAG] Done"
    done
done

if is_truthy "$AGGREGATE_RESULTS"; then
    echo ""
    echo ">>> Aggregating evaluation results"
    if is_truthy "$DRY_RUN"; then
        run_cmd python scripts/analysis/aggregate_results.py --dir "$EVAL_OUTPUT" --output "$AGG_OUTPUT"
    else
        python scripts/analysis/aggregate_results.py --dir "$EVAL_OUTPUT" --output "$AGG_OUTPUT" \
            || echo "WARNING: aggregate_results.py failed (non-critical)"
    fi
fi

echo ""
echo "============================================================"
echo "  BN regular-accum linear probe complete. $(date)"
echo "  Runs   : $LP_OUTPUT"
echo "  Eval   : $EVAL_OUTPUT"
echo "  Summary: ${AGG_OUTPUT}.csv / ${AGG_OUTPUT}.md"
echo "============================================================"
