#!/bin/bash
# ============================================================
# Linear Probe for VICReg Two-Steps Ablation Checkpoints
#
# Follows examples/experiments/downstream/run_comparison_4096_bs32_ln_linear_probe.sh,
# but evaluates the VICReg two-step ablation checkpoints.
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

if [ -z "${CKPT_DIR:-}" ]; then
    if [ -d "./pretrained_checkpoints/checkpoints_vicreg_twosteps_ablation" ]; then
        CKPT_DIR="./pretrained_checkpoints/checkpoints_vicreg_twosteps_ablation"
    elif [ -d "./checkpoints_vicreg_twosteps_ablation" ]; then
        CKPT_DIR="./checkpoints_vicreg_twosteps_ablation"
    else
        CKPT_DIR="./pretrained_checkpoints/checkpoints_vicreg_twosteps_ablation"
    fi
fi
LP_OUTPUT=${LP_OUTPUT:-"./runs_linear_probe_vicreg_twosteps_ablation"}
EVAL_OUTPUT=${EVAL_OUTPUT:-"./eval_linear_probe_vicreg_twosteps_ablation"}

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

# Space-separated list, e.g.
# VARIANTS="normal_phase_stopgrad no_detach_global_phase phase2_only_stopgrad"
VARIANTS=${VARIANTS:-"no_detach_global_phase phase2_only_stopgrad"}

mkdir -p "$LP_OUTPUT" "$EVAL_OUTPUT"

echo "============================================"
echo "  Linear Probe: VICReg Two-Steps Ablation"
echo "============================================"
echo "Date           : $(date)"
echo "Dataset        : $DATASET"
echo "Model          : $MODEL"
echo "Fold           : $FOLD"
echo "Seeds          : $SEEDS"
echo "Variants       : $VARIANTS"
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

ckpt_file_for_variant() {
    local variant="$1"
    case "$variant" in
        normal_phase_stopgrad)
            echo "pretrain_vicreg_twosteps_fold${FOLD}.pth"
            ;;
        no_detach_global_phase)
            echo "pretrain_vicreg_twosteps_fold${FOLD}_no_detach_global.pth"
            ;;
        phase2_only_stopgrad)
            echo "pretrain_vicreg_twosteps_fold${FOLD}.pth"
            ;;
        *)
            echo "Error: unknown ablation variant '$variant'" >&2
            return 1
            ;;
    esac
}

resolve_ckpt_path() {
    local variant="$1"
    local ckpt_file
    ckpt_file="$(ckpt_file_for_variant "$variant")"

    local preferred="$CKPT_DIR/$variant/$ckpt_file"
    local old_fallback="$CKPT_DIR/old/$variant/$ckpt_file"

    if [ -f "$preferred" ]; then
        echo "$preferred"
    elif [ -f "$old_fallback" ]; then
        echo "$old_fallback"
    else
        echo "Error: missing checkpoint for $variant" >&2
        echo "       Tried: $preferred" >&2
        echo "       Tried: $old_fallback" >&2
        return 1
    fi
}

for VARIANT in $VARIANTS; do
    resolve_ckpt_path "$VARIANT" >/dev/null
done

# ============================================================
# Run Linear Probe + Evaluation
# ============================================================
for VARIANT in $VARIANTS; do
    CKPT_PATH="$(resolve_ckpt_path "$VARIANT")"
    TAG="$VARIANT"

    echo ""
    echo "============================================================"
    echo "Evaluating Variant : $TAG"
    echo "Checkpoint         : $CKPT_PATH"
    echo "Fold               : $FOLD"
    echo "============================================================"

    for SEED in $SEEDS; do
        echo "  ---- [$TAG] fold=$FOLD seed=$SEED ----"

        LP_ROOT="$LP_OUTPUT/$TAG/fold_${FOLD}/seed_${SEED}"
        RUN_CONFIG_MARKER="linear_probe_config.variant=${TAG}.fold=${FOLD}.seed=${SEED}.ckpt=$(basename "$CKPT_PATH").ckpt_path=${CKPT_PATH}.freeze=backbone.head=${HEAD_TYPE}.fusion=${SLICE_FUSION}.label_fraction=${LABEL_FRACTION}.dino_container=${DINOV2_PRETRAINED_CONTAINER}"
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
echo "  All ablation linear probe experiments completed! $(date)"
echo "============================================"
