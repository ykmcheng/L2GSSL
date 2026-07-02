#!/bin/bash
# ============================================================
# Full Fine-tune for comparison_4096_bs16_ln checkpoints
#
# Uses pretrained SSL checkpoints, then fully fine-tunes on the LIDC
# training set. Unlike linear probe, this keeps --freeze_mode none.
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
EPOCHS=${EPOCHS:-100}
FOLD=${FOLD:-0}

DEFAULT_CKPT_DIR="./pretrained_checkpoints/comparison_MST_4096_bs32_ln_withdino"
ALT_CKPT_DIR="./pretrained_checkpoints/comparison_4096_bs32_ln"
LEGACY_CKPT_DIR="./pretrained_checkpoints_comparison_4096_bs32_ln"
if [ -z "${CKPT_DIR:-}" ]; then
    if [ -d "$DEFAULT_CKPT_DIR" ]; then
        CKPT_DIR="$DEFAULT_CKPT_DIR"
    elif [ -d "$ALT_CKPT_DIR" ]; then
        CKPT_DIR="$ALT_CKPT_DIR"
    else
        CKPT_DIR="$LEGACY_CKPT_DIR"
    fi
fi

FINETUNE_OUTPUT=${FINETUNE_OUTPUT:-"./runs_finetune_comparison_MST_4096_bs32_ln_withdino"}
EVAL_OUTPUT=${EVAL_OUTPUT:-"./eval_finetune_comparison_MST_4096_bs32_ln_withdino"}

# Minimal full fine-tune recipe:
# keep the pretrained init, unfreeze all layers, train every method for the
# same epoch budget, and still evaluate the validation-best checkpoint.
NO_EARLY_STOPPING=${NO_EARLY_STOPPING:-1}
PATIENCE=${PATIENCE:-20}
MIN_DELTA=${MIN_DELTA:-1e-4}
LABEL_FRACTIONS=${LABEL_FRACTIONS:-${LABEL_FRACTION:-"0.1 0.25 1.0"}}
LABEL_SMOOTHING=${LABEL_SMOOTHING:-0.0}
BENCHMARK=${BENCHMARK:-AUC_ROC}
HEAD_TYPE=${HEAD_TYPE:-linear}
SLICE_FUSION=${SLICE_FUSION:-transformer}
BATCH_SIZE=${BATCH_SIZE:-2}
ACCUM_STEPS=${ACCUM_STEPS:-1}
WORKERS=${WORKERS:-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-5}
USE_TTA=${USE_TTA:-1}
DINOV2_PRETRAINED_CONTAINER=${DINOV2_PRETRAINED_CONTAINER:-1}
INCLUDE_DINOV2_BASELINE=${INCLUDE_DINOV2_BASELINE:-0}
DRY_RUN=${DRY_RUN:-0}

# Space-separated list, e.g. METHODS="vicreg vicreg_twosteps"
#METHODS=${METHODS:-"moco simsiam vicreg vicreg_twosteps"}
METHODS=${METHODS:-"moco vicreg_twosteps"}
RUN_METHODS="$METHODS"
if [ "$INCLUDE_DINOV2_BASELINE" = "1" ]; then
    case " $RUN_METHODS " in
        *" mst_dinov2 "*) ;;
        *) RUN_METHODS="$RUN_METHODS mst_dinov2" ;;
    esac
fi

mkdir -p "$FINETUNE_OUTPUT" "$EVAL_OUTPUT"

echo "============================================"
echo "  Full Fine-tune: comparison_4096_bs16_ln"
echo "============================================"
echo "Date           : $(date)"
echo "Dataset        : $DATASET"
echo "Model          : $MODEL"
echo "Fold           : $FOLD"
echo "Seeds          : $SEEDS"
echo "Methods        : $RUN_METHODS"
echo "Epochs         : $EPOCHS"
echo "Checkpoints Dir: $CKPT_DIR"
echo "Finetune Output: $FINETUNE_OUTPUT"
echo "Eval Output    : $EVAL_OUTPUT"
echo "Label Fractions: $LABEL_FRACTIONS"
echo "Freeze Mode    : none"
echo "Head/Fusion    : $HEAD_TYPE / $SLICE_FUSION"
echo "Batch/Accum    : $BATCH_SIZE / $ACCUM_STEPS"
echo "Weight Decay   : $WEIGHT_DECAY"
echo "Early Stopping : $([ "$NO_EARLY_STOPPING" = "1" ] && echo "disabled" || echo "enabled")"
echo "Use TTA        : $USE_TTA"
echo "DINO container: $DINOV2_PRETRAINED_CONTAINER"
echo "DINO baseline : $INCLUDE_DINOV2_BASELINE"
echo "Dry run        : $DRY_RUN"
echo "============================================"

if [ ! -d "$CKPT_DIR" ]; then
    echo "Error: checkpoint directory does not exist: $CKPT_DIR" >&2
    echo "       Expected $DEFAULT_CKPT_DIR, $ALT_CKPT_DIR, or $LEGACY_CKPT_DIR; or set CKPT_DIR=..." >&2
    exit 1
fi

for METHOD in $RUN_METHODS; do
    if [ "$METHOD" = "mst_dinov2" ]; then
        continue
    fi
    CKPT_PATH="$CKPT_DIR/pretrain_${METHOD}_fold${FOLD}.pth"
    if [ ! -f "$CKPT_PATH" ]; then
        echo "Error: missing checkpoint for $METHOD fold=$FOLD: $CKPT_PATH" >&2
        exit 1
    fi
done

# ============================================================
# Run Full Fine-tune + Evaluation
# ============================================================
for METHOD in $RUN_METHODS; do
    if [ "$METHOD" = "mst_dinov2" ]; then
        CKPT_PATH=""
        CKPT_BASENAME="none_dinov2_only"
        METHOD_DINOV2_CONTAINER=1
    else
        CKPT_PATH="$CKPT_DIR/pretrain_${METHOD}_fold${FOLD}.pth"
        CKPT_BASENAME="$(basename "$CKPT_PATH")"
        METHOD_DINOV2_CONTAINER="$DINOV2_PRETRAINED_CONTAINER"
    fi
    TAG="$METHOD"

    echo ""
    echo "============================================================"
    echo "Fine-tuning Method: $TAG"
    echo "Checkpoint        : ${CKPT_PATH:-None (DINOv2 init only)}"
    echo "DINO container    : $METHOD_DINOV2_CONTAINER"
    echo "Fold              : $FOLD"
    echo "Label Fractions   : $LABEL_FRACTIONS"
    echo "============================================================"

    for LABEL_FRACTION in $LABEL_FRACTIONS; do
        for SEED in $SEEDS; do
            echo "  ---- [$TAG] frac=$LABEL_FRACTION fold=$FOLD seed=$SEED ----"

            OUT_ROOT="$FINETUNE_OUTPUT/$TAG/frac_${LABEL_FRACTION}/fold_${FOLD}/seed_${SEED}"
            RUN_CONFIG_MARKER="finetune_full_config.method=${TAG}.fold=${FOLD}.seed=${SEED}.ckpt=${CKPT_BASENAME}.freeze=none.head=${HEAD_TYPE}.fusion=${SLICE_FUSION}.label_fraction=${LABEL_FRACTION}.dino_container=${METHOD_DINOV2_CONTAINER}.epochs=${EPOCHS}.no_early_stopping=${NO_EARLY_STOPPING}"
            LATEST_RUN=$(find "$OUT_ROOT/$DATASET" -maxdepth 1 -type d -name "${MODEL}_*" -print 2>/dev/null | sort -r | head -n 1 || true)

            if [ -n "$LATEST_RUN" ] && [ -f "$LATEST_RUN/best_checkpoint.json" ] && [ -f "$LATEST_RUN/run_config_marker.txt" ] && grep -Fxq "$RUN_CONFIG_MARKER" "$LATEST_RUN/run_config_marker.txt"; then
                echo "  [OK] Full finetune weights exist with matching config, skipping training: $LATEST_RUN"
            else
                if [ -n "$LATEST_RUN" ] && [ -f "$LATEST_RUN/best_checkpoint.json" ]; then
                    echo "  [INFO] Existing run is missing/mismatched config marker, retraining instead: $LATEST_RUN"
                fi
                echo "  >>> Full fine-tuning..."
                TRAIN_CMD=(
                    python scripts/main_train.py
                    --dataset "$DATASET"
                    --model "$MODEL"
                    --freeze_mode none
                    --label_fraction "$LABEL_FRACTION"
                    --label_seed "$SEED"
                    --label_smoothing "$LABEL_SMOOTHING"
                    --fold "$FOLD"
                    --epochs "$EPOCHS"
                    --based_benchmark "$BENCHMARK"
                    --path_root_output "$OUT_ROOT"
                    --patience "$PATIENCE"
                    --min_delta "$MIN_DELTA"
                    --head_type "$HEAD_TYPE"
                    --slice_fusion "$SLICE_FUSION"
                    --batch_size "$BATCH_SIZE"
                    --accum_steps "$ACCUM_STEPS"
                    --workers "$WORKERS"
                    --weight_decay "$WEIGHT_DECAY"
                )
                if [ -n "$CKPT_PATH" ]; then
                    TRAIN_CMD+=(--init_backbone_ckpt "$CKPT_PATH")
                fi
                if [ "$METHOD_DINOV2_CONTAINER" = "1" ]; then
                    TRAIN_CMD+=(--dinov2_pretrained_container)
                fi
                if [ "$NO_EARLY_STOPPING" = "1" ]; then
                    TRAIN_CMD+=(--no_early_stopping)
                fi

                if [ "$DRY_RUN" = "1" ]; then
                    printf '  DRY_RUN train:'
                    printf ' %q' "${TRAIN_CMD[@]}"
                    printf '\n'
                else
                    "${TRAIN_CMD[@]}"
                fi

                LATEST_RUN=$(find "$OUT_ROOT/$DATASET" -maxdepth 1 -type d -name "${MODEL}_*" -print 2>/dev/null | sort -r | head -n 1 || true)
                if [ -n "$LATEST_RUN" ] && [ "$DRY_RUN" != "1" ]; then
                    printf '%s\n' "$RUN_CONFIG_MARKER" > "$LATEST_RUN/run_config_marker.txt"
                fi
            fi

            if [ -z "$LATEST_RUN" ]; then
                if [ "$DRY_RUN" = "1" ]; then
                    RUN_FOLDER_NAME="$DATASET/${MODEL}_${SLICE_FUSION}_${HEAD_TYPE}_DRY_RUN"
                else
                    echo "  WARNING: No run folder found after fine-tuning, skipping eval" >&2
                    continue
                fi
            else
                RUN_FOLDER_NAME=$(echo "$LATEST_RUN" | sed "s|${OUT_ROOT}/||")
            fi

            EVAL_DIR="$EVAL_OUTPUT/$TAG/frac_${LABEL_FRACTION}/fold_${FOLD}/seed_${SEED}"
            PREDICT_CMD=(
                python scripts/main_predict.py
                --run_dir "$OUT_ROOT"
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

            echo "  >>> [$TAG] frac=$LABEL_FRACTION fold=$FOLD seed=$SEED Done [OK]"
        done
    done
done

# ============================================================
# Aggregate Results
# ============================================================
echo ""
echo "============================================"
echo ">>> Generating summary report..."
if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN aggregate: python scripts/analysis/aggregate_results.py --dir $EVAL_OUTPUT --output ${EVAL_OUTPUT}/summary_finetune_full_fold${FOLD}"
else
    python scripts/analysis/aggregate_results.py \
        --dir "$EVAL_OUTPUT" \
        --output "${EVAL_OUTPUT}/summary_finetune_full_fold${FOLD}" \
        || echo "WARNING: aggregate_results.py failed (non-critical)"
fi
echo "============================================"
echo "  All full fine-tune experiments completed! $(date)"
echo "============================================"
