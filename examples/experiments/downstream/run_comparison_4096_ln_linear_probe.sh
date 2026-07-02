#!/bin/bash
# ============================================================
# Linear Probe for comparison_4096_bs16_ln checkpoints
#
# Uses the current examples/experiments/downstream repo-root layout and
# fold-tagged checkpoint filenames.
# ============================================================

set -euo pipefail
set -x

# examples/experiments/downstream -> repo root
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

# ============================================================
# Parameters
# ============================================================
DATASET=${DATASET:-"LIDC"}
MODEL=${MODEL:-"DinoV2ClassifierSlice"}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-50}
FOLD=${FOLD:-0}

CKPT_DIR=${CKPT_DIR:-"./pretrained_checkpoints/comparison_MST_4096_bs32_ln_withdino"}
LP_OUTPUT=${LP_OUTPUT:-"./runs_linear_probe_comparison_MST_4096_bs32_ln_withdino"}
EVAL_OUTPUT=${EVAL_OUTPUT:-"./eval_linear_probe_comparison_MST_4096_bs32_ln_withdino"}

PATIENCE=${PATIENCE:-50}
MIN_DELTA=${MIN_DELTA:-1e-4}
LABEL_FRACTION=${LABEL_FRACTION:-1.0}
LABEL_SMOOTHING=${LABEL_SMOOTHING:-0.0}
BENCHMARK=${BENCHMARK:-AUC_ROC}
HEAD_TYPE=${HEAD_TYPE:-linear}
SLICE_FUSION=${SLICE_FUSION:-transformer}
BATCH_SIZE=${BATCH_SIZE:-2}
ACCUM_STEPS=${ACCUM_STEPS:-1}
WORKERS=${WORKERS:-4}
USE_TTA=${USE_TTA:-1}
DINOV2_PRETRAINED_CONTAINER=${DINOV2_PRETRAINED_CONTAINER:-1}
DRY_RUN=${DRY_RUN:-0}

# Space-separated list, e.g. METHODS="vicreg vicreg_twosteps"
#METHODS=${METHODS:-"moco simsiam vicreg vicreg_twosteps"}
METHODS=${METHODS:-"moco vicreg_twosteps"}
mkdir -p "$LP_OUTPUT" "$EVAL_OUTPUT"

echo "============================================"
echo "  Linear Probe: comparison_MST_4096_bs32_ln_withdino"
echo "============================================"
echo "Date           : $(date)"
echo "Dataset        : $DATASET"
echo "Model          : $MODEL"
echo "Fold           : $FOLD"
echo "Seeds          : $SEEDS"
echo "Methods        : $METHODS"
echo "Epochs         : $EPOCHS"
echo "Checkpoints Dir: $CKPT_DIR"
echo "LP Output      : $LP_OUTPUT"
echo "Eval Output    : $EVAL_OUTPUT"
echo "Head/Fusion    : $HEAD_TYPE / $SLICE_FUSION"
echo "Batch/Accum    : $BATCH_SIZE / $ACCUM_STEPS"
echo "Use TTA        : $USE_TTA"
echo "DINO container: $DINOV2_PRETRAINED_CONTAINER"
echo "Dry run        : $DRY_RUN"
echo "============================================"

if [ ! -d "$CKPT_DIR" ]; then
    echo "Error: checkpoint directory does not exist: $CKPT_DIR" >&2
    exit 1
fi

for METHOD in $METHODS; do
    CKPT_PATH="$CKPT_DIR/pretrain_${METHOD}_fold${FOLD}.pth"
    if [ ! -f "$CKPT_PATH" ]; then
        echo "Error: missing checkpoint for $METHOD fold=$FOLD: $CKPT_PATH" >&2
        exit 1
    fi
done

# ============================================================
# Run Linear Probe + Evaluation
# ============================================================
for METHOD in $METHODS; do
    CKPT_PATH="$CKPT_DIR/pretrain_${METHOD}_fold${FOLD}.pth"
    TAG="$METHOD"

    echo ""
    echo "============================================================"
    echo "Evaluating Method : $TAG"
    echo "Checkpoint        : $CKPT_PATH"
    echo "Fold              : $FOLD"
    echo "============================================================"

    for SEED in $SEEDS; do
        echo "  ---- [$TAG] fold=$FOLD seed=$SEED ----"

        LP_ROOT="$LP_OUTPUT/$TAG/fold_${FOLD}/seed_${SEED}"
        RUN_CONFIG_MARKER="linear_probe_config.method=${TAG}.fold=${FOLD}.seed=${SEED}.ckpt=$(basename "$CKPT_PATH").freeze=backbone.head=${HEAD_TYPE}.fusion=${SLICE_FUSION}.label_fraction=${LABEL_FRACTION}.dino_container=${DINOV2_PRETRAINED_CONTAINER}"
        LATEST_RUN=$(find "$LP_ROOT/$DATASET" -maxdepth 1 -type d -name "${MODEL}_*" -print 2>/dev/null | sort -r | head -n 1 || true)

        if [ -n "$LATEST_RUN" ] && [ -f "$LATEST_RUN/best_checkpoint.json" ] && [ -f "$LATEST_RUN/run_config_marker.txt" ] && grep -Fxq "$RUN_CONFIG_MARKER" "$LATEST_RUN/run_config_marker.txt"; then
            echo "  [OK] Linear probe weights exist with matching config, skipping training: $LATEST_RUN"
        else
            if [ -n "$LATEST_RUN" ] && [ -f "$LATEST_RUN/best_checkpoint.json" ]; then
                echo "  [INFO] Existing run is missing/mismatched config marker, retraining instead: $LATEST_RUN"
            fi
            echo "  >>> Linear probing..."
            TRAIN_CMD=(
                python scripts/main_train.py
                --dataset "$DATASET"
                --model "$MODEL"
                --init_backbone_ckpt "$CKPT_PATH"
                --freeze_mode backbone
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
            if [ "$DINOV2_PRETRAINED_CONTAINER" = "1" ]; then
                TRAIN_CMD+=(--dinov2_pretrained_container)
            fi

            if [ "$DRY_RUN" = "1" ]; then
                printf '  DRY_RUN train:'
                printf ' %q' "${TRAIN_CMD[@]}"
                printf '\n'
            else
                "${TRAIN_CMD[@]}"
            fi

            LATEST_RUN=$(find "$LP_ROOT/$DATASET" -maxdepth 1 -type d -name "${MODEL}_*" -print 2>/dev/null | sort -r | head -n 1 || true)
            if [ -n "$LATEST_RUN" ] && [ "$DRY_RUN" != "1" ]; then
                printf '%s\n' "$RUN_CONFIG_MARKER" > "$LATEST_RUN/run_config_marker.txt"
            fi
        fi

        if [ -z "$LATEST_RUN" ]; then
            if [ "$DRY_RUN" = "1" ]; then
                RUN_FOLDER_NAME="$DATASET/${MODEL}_${SLICE_FUSION}_${HEAD_TYPE}_DRY_RUN"
            else
                echo "  WARNING: No run folder found after training, skipping eval" >&2
                continue
            fi
        else
            RUN_FOLDER_NAME=$(echo "$LATEST_RUN" | sed "s|${LP_ROOT}/||")
        fi

        EVAL_DIR="$EVAL_OUTPUT/$TAG/fold_${FOLD}/seed_${SEED}"
        PREDICT_CMD=(
            python scripts/main_predict.py
            --run_dir "$LP_ROOT"
            --run_folder "$RUN_FOLDER_NAME"
            --output_dir "$EVAL_DIR"
            --fold "$FOLD"
        )
        if [ "$USE_TTA" = "1" ]; then
            PREDICT_CMD+=(--use_tta)
        fi

        echo "  >>> Evaluating..."
        if [ "$DRY_RUN" = "1" ]; then
            printf '  DRY_RUN eval:'
            printf ' %q' "${PREDICT_CMD[@]}"
            printf '\n'
        else
            "${PREDICT_CMD[@]}"
        fi

        echo "  >>> [$TAG] fold=$FOLD seed=$SEED Done [OK]"
    done
done

# ============================================================
# Aggregate Results
# ============================================================
echo ""
echo "============================================"
echo ">>> Generating summary report..."
if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN aggregate: python scripts/analysis/aggregate_results.py --dir $EVAL_OUTPUT --output ${EVAL_OUTPUT}/summary_linear_probe_fold${FOLD}"
else
    python scripts/analysis/aggregate_results.py \
        --dir "$EVAL_OUTPUT" \
        --output "${EVAL_OUTPUT}/summary_linear_probe_fold${FOLD}" \
        || echo "WARNING: aggregate_results.py failed (non-critical)"
fi
echo "============================================"
echo "  All linear probe experiments completed! $(date)"
echo "============================================"
