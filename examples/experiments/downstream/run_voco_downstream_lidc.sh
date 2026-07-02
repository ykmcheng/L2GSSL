#!/bin/bash
# ============================================================
# VoCo downstream linear probe / finetune on LIDC.
# Finds VoCo nodule-pretrain backbones for monai0/monai1, trains
# a 3D Swin downstream classifier, then evaluates on the test split.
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

PYTHON_BIN=${PYTHON_BIN:-python3}
DATA_ROOT=${DATA_ROOT:-/work/ykmchen1003/LIDC-IDRI/}
PRETRAIN_CKPT_ROOT=${PRETRAIN_CKPT_ROOT:-./pretrained_checkpoints/voco_nodule_lidc}
OUTPUT_ROOT=${OUTPUT_ROOT:-./runs_voco_downstream_lidc}
EVAL_ROOT=${EVAL_ROOT:-./eval_voco_downstream_lidc}
LOG_ROOT=${LOG_ROOT:-./logs/voco_downstream_lidc}

FOLD=${FOLD:-0}
VARIANTS=${VARIANTS:-"monai0 monai1"}
MODES=${MODES:-"linear_probe finetune"}
FRACTIONS=${FRACTIONS:-"1.0"}
SEEDS=${SEEDS:-"0"}

BATCH_SIZE=${BATCH_SIZE:-1}
ACCUM_STEPS=${ACCUM_STEPS:-1}
WORKERS=${WORKERS:-4}
FEATURE_SIZE=${FEATURE_SIZE:-48}
PROJECTION_DIM=${PROJECTION_DIM:-2048}
MODEL_INPUT_SIZE=${MODEL_INPUT_SIZE:-64,64,64}
NODULE_SIZE=${NODULE_SIZE:-224,224,32}
USE_CHECKPOINT=${USE_CHECKPOINT:-1}
BASED_BENCHMARK=${BASED_BENCHMARK:-AUC_ROC}
USE_TTA=${USE_TTA:-0}
NO_EARLY_STOPPING=${NO_EARLY_STOPPING:-1}
SKIP_EXISTING=${SKIP_EXISTING:-1}
DRY_RUN=${DRY_RUN:-0}
RUN_AGGREGATE=${RUN_AGGREGATE:-1}

LINEAR_PROBE_EPOCHS=${LINEAR_PROBE_EPOCHS:-50}
LINEAR_PROBE_LR=${LINEAR_PROBE_LR:-1e-4}
FINETUNE_EPOCHS=${FINETUNE_EPOCHS:-50}
FINETUNE_LR=${FINETUNE_LR:-1e-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-5}

case "${USE_CHECKPOINT,,}" in
    1|true|yes|y|on) CHECKPOINT_ARGS=(--use_checkpoint) ;;
    0|false|no|n|off) CHECKPOINT_ARGS=(--no-use_checkpoint) ;;
    *) echo "Error: USE_CHECKPOINT must be 1/0 or true/false. Got: $USE_CHECKPOINT" >&2; exit 1 ;;
esac

case "${USE_TTA,,}" in
    1|true|yes|y|on) TTA_ARGS=(--use_tta) ;;
    0|false|no|n|off) TTA_ARGS=() ;;
    *) echo "Error: USE_TTA must be 1/0 or true/false. Got: $USE_TTA" >&2; exit 1 ;;
esac

case "${NO_EARLY_STOPPING,,}" in
    1|true|yes|y|on) EARLY_STOP_ARGS=(--no_early_stopping) ;;
    0|false|no|n|off) EARLY_STOP_ARGS=() ;;
    *) echo "Error: NO_EARLY_STOPPING must be 1/0 or true/false. Got: $NO_EARLY_STOPPING" >&2; exit 1 ;;
esac

if [ "$DRY_RUN" != "1" ] && [ ! -f "$DATA_ROOT/preprocessed/splits/split.csv" ]; then
    echo "Error: LIDC split file not found: $DATA_ROOT/preprocessed/splits/split.csv" >&2
    exit 1
fi

mkdir -p "$OUTPUT_ROOT" "$EVAL_ROOT" "$LOG_ROOT"

find_pretrain_ckpt() {
    local variant="$1"
    local fold="$2"
    "$PYTHON_BIN" - "$PRETRAIN_CKPT_ROOT" "$variant" "$fold" <<'PY_FIND_CKPT'
import sys
from pathlib import Path
root = Path(sys.argv[1])
variant = sys.argv[2]
fold = sys.argv[3]
name = f"pretrain_voco_original_fold{fold}_swin_backbone.pth"
paths = [p for p in root.rglob(name) if variant in p.parent.name]
paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
if paths:
    print(paths[0])
PY_FIND_CKPT
}

find_latest_run_folder() {
    local train_root="$1"
    "$PYTHON_BIN" - "$train_root" <<'PY_FIND_RUN'
import sys
from pathlib import Path
root = Path(sys.argv[1]) / "LIDC"
paths = [p.parent for p in root.rglob("best_checkpoint.json")]
paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
if paths:
    print(paths[0].relative_to(Path(sys.argv[1])))
PY_FIND_RUN
}

mode_config() {
    local mode="$1"
    case "$mode" in
        linear_probe) echo "backbone $LINEAR_PROBE_EPOCHS $LINEAR_PROBE_LR" ;;
        finetune) echo "none $FINETUNE_EPOCHS $FINETUNE_LR" ;;
        *) echo "Error: unknown mode '$mode'. Use linear_probe or finetune" >&2; return 1 ;;
    esac
}

echo "============================================"
echo "  VoCo Downstream LIDC"
echo "============================================"
echo "Date              : $(date)"
echo "Data root         : $DATA_ROOT"
echo "Pretrain ckpt root: $PRETRAIN_CKPT_ROOT"
echo "Output root       : $OUTPUT_ROOT"
echo "Eval root         : $EVAL_ROOT"
echo "Fold              : $FOLD"
echo "Variants          : $VARIANTS"
echo "Modes             : $MODES"
echo "Fractions         : $FRACTIONS"
echo "Seeds             : $SEEDS"
echo "Batch/accum       : $BATCH_SIZE/$ACCUM_STEPS"
echo "Workers           : $WORKERS"
echo "Dry run           : $DRY_RUN"
echo "Skip existing     : $SKIP_EXISTING"
echo "============================================"

for MODE in $MODES; do
    read -r FREEZE_MODE EPOCHS BASE_LR <<< "$(mode_config "$MODE")"
    for VARIANT in $VARIANTS; do
        PRETRAIN_CKPT="$(find_pretrain_ckpt "$VARIANT" "$FOLD")"
        if [ -z "$PRETRAIN_CKPT" ]; then
            if [ "$DRY_RUN" = "1" ]; then
                PRETRAIN_CKPT="$PRETRAIN_CKPT_ROOT/DRYRUN_${VARIANT}/pretrain_voco_original_fold${FOLD}_swin_backbone.pth"
                echo "DRY_RUN: using placeholder checkpoint path for variant=$VARIANT: $PRETRAIN_CKPT"
            else
                echo "Error: could not find VoCo pretrain backbone for variant=$VARIANT fold=$FOLD under $PRETRAIN_CKPT_ROOT" >&2
                exit 1
            fi
        fi
        for FRAC in $FRACTIONS; do
            for SEED in $SEEDS; do
                TRAIN_ROOT="$OUTPUT_ROOT/$MODE/$VARIANT/frac_$FRAC/seed_$SEED/fold_$FOLD"
                EVAL_OUT="$EVAL_ROOT/${MODE}_${VARIANT}/frac_$FRAC/seed_$SEED"
                LOG_PATH="$LOG_ROOT/${MODE}_${VARIANT}_frac${FRAC}_seed${SEED}_fold${FOLD}.log"
                mkdir -p "$TRAIN_ROOT" "$EVAL_OUT" "$LOG_ROOT"

                TRAIN_CMD=(
                    "$PYTHON_BIN" scripts/main_train_voco.py
                    --data_root "$DATA_ROOT"
                    --init_backbone_ckpt "$PRETRAIN_CKPT"
                    --label_fraction "$FRAC"
                    --label_seed "$SEED"
                    --freeze_mode "$FREEZE_MODE"
                    --base_lr "$BASE_LR"
                    --weight_decay "$WEIGHT_DECAY"
                    --epochs "$EPOCHS"
                    --batch_size "$BATCH_SIZE"
                    --accum_steps "$ACCUM_STEPS"
                    --workers "$WORKERS"
                    --fold "$FOLD"
                    --based_benchmark "$BASED_BENCHMARK"
                    --path_root_output "$TRAIN_ROOT"
                    --feature_size "$FEATURE_SIZE"
                    --projection_dim "$PROJECTION_DIM"
                    --model_input_size "$MODEL_INPUT_SIZE"
                    --nodule_size "$NODULE_SIZE"
                    "${CHECKPOINT_ARGS[@]}"
                    "${EARLY_STOP_ARGS[@]}"
                )

                if [ "$SKIP_EXISTING" = "1" ] && [ -n "$(find_latest_run_folder "$TRAIN_ROOT")" ]; then
                    echo "Skipping existing train run: $TRAIN_ROOT"
                elif [ "$DRY_RUN" = "1" ]; then
                    printf 'DRY_RUN train:'
                    printf ' %q' "${TRAIN_CMD[@]}"
                    printf '
'
                else
                    set +e
                    "${TRAIN_CMD[@]}" 2>&1 | tee "$LOG_PATH"
                    TRAIN_EXIT=${PIPESTATUS[0]}
                    set -e
                    if [ "$TRAIN_EXIT" -ne 0 ]; then
                        echo "Training failed for mode=$MODE variant=$VARIANT frac=$FRAC seed=$SEED" >&2
                        exit "$TRAIN_EXIT"
                    fi
                fi

                RUN_FOLDER="$(find_latest_run_folder "$TRAIN_ROOT")"
                if [ -z "$RUN_FOLDER" ]; then
                    if [ "$DRY_RUN" = "1" ]; then
                        RUN_FOLDER="LIDC/VoCoSwinClassifier_${FREEZE_MODE}_DRYRUN"
                    else
                        echo "Error: no best_checkpoint.json found under $TRAIN_ROOT" >&2
                        exit 1
                    fi
                fi

                PRED_CMD=(
                    "$PYTHON_BIN" scripts/main_predict_voco.py
                    --run_dir "$TRAIN_ROOT"
                    --run_folder "$RUN_FOLDER"
                    --output_dir "$EVAL_OUT"
                    --data_root "$DATA_ROOT"
                    --split test
                    --fold "$FOLD"
                    --eval_dataset LIDC
                    "${TTA_ARGS[@]}"
                )

                if [ "$DRY_RUN" = "1" ]; then
                    printf 'DRY_RUN predict:'
                    printf ' %q' "${PRED_CMD[@]}"
                    printf '
'
                else
                    "${PRED_CMD[@]}" 2>&1 | tee -a "$LOG_PATH"
                fi
            done
        done
    done
done

if [ "$DRY_RUN" != "1" ] && [ "$RUN_AGGREGATE" = "1" ]; then
    "$PYTHON_BIN" scripts/analysis/aggregate_results.py --dir "$EVAL_ROOT" --output "$EVAL_ROOT/summary"
fi

echo "VoCo downstream pipeline finished. $(date)"
