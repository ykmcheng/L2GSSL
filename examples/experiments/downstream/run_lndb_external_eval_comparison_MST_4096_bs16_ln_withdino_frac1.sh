#!/bin/bash
# ============================================================
# LNDb external zero-shot evaluation for
# runs_finetune_comparison_MST_4096_bs16_ln_withdino, frac_1.0.
#
# Each LIDC-finetuned model is evaluated directly on the LNDb
# LIDC-style external test set. No LNDb training or threshold tuning.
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

RUN_ROOT=${RUN_ROOT:-"./runs_finetune_comparison_MST_4096_bs16_ln_withdino"}
LNDB_ROOT=${LNDB_ROOT:-"/mnt/D/ykmchen/LNDb/LIDC_style_external_test"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"./eval_lndb_finetune_comparison_MST_4096_bs16_ln_withdino_frac025"}
MODEL=${MODEL:-"DinoV2ClassifierSlice"}
FOLD=${FOLD:-0}
FRACTION=${FRACTION:-"frac_0.25"}
SEEDS=${SEEDS:-"0 1 2"}
USE_TTA=${USE_TTA:-1}
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-1}

# Space-separated list. If empty, all method directories under RUN_ROOT are used.
METHODS=${METHODS:-""}

is_truthy() {
    case "${1,,}" in
        1|true|yes|y|on) return 0 ;;
        *) return 1 ;;
    esac
}

normalize_seed() {
    local seed="$1"
    if [[ "$seed" == seed_* ]]; then
        echo "$seed"
    else
        echo "seed_$seed"
    fi
}

latest_valid_run() {
    local lidc_run_root="$1"
    local latest_run=""
    local latest_mtime=0

    if [ ! -d "$lidc_run_root" ]; then
        return 0
    fi

    while IFS= read -r -d '' candidate_run; do
        if [ ! -f "$candidate_run/best_checkpoint.json" ]; then
            continue
        fi
        local mtime
        mtime=$(stat -c %Y "$candidate_run")
        if [ "$mtime" -gt "$latest_mtime" ]; then
            latest_mtime="$mtime"
            latest_run="$candidate_run"
        fi
    done < <(find "$lidc_run_root" -maxdepth 1 -mindepth 1 -type d -name "${MODEL}_*" -print0)

    echo "$latest_run"
}

if [ ! -d "$RUN_ROOT" ]; then
    echo "Error: run root does not exist: $RUN_ROOT" >&2
    exit 1
fi
if [ ! -f "$LNDB_ROOT/preprocessed/splits/split.csv" ]; then
    echo "Error: LNDb split file not found: $LNDB_ROOT/preprocessed/splits/split.csv" >&2
    echo "Run scripts/preprocessing/lndb/prepare_external_test_lidc_style.py first or set LNDB_ROOT." >&2
    exit 1
fi
if [ ! -d "$LNDB_ROOT/preprocessed_crop/data" ]; then
    echo "Error: LNDb image directory not found: $LNDB_ROOT/preprocessed_crop/data" >&2
    exit 1
fi

if [ -z "$METHODS" ]; then
    mapfile -t METHOD_LIST < <(find "$RUN_ROOT" -maxdepth 1 -mindepth 1 -type d -printf '%f\n' | sort)
else
    # shellcheck disable=SC2206
    METHOD_LIST=($METHODS)
fi

mkdir -p "$OUTPUT_ROOT"

if [ "${#METHOD_LIST[@]}" -eq 0 ]; then
    echo "Error: no method directories found under $RUN_ROOT" >&2
    exit 1
fi

echo "============================================"
echo "  LNDb External Zero-shot Eval: MST bs16 LN with DINO, frac_0.25"
echo "============================================"
echo "Date        : $(date)"
echo "Run root    : $RUN_ROOT"
echo "Methods     : ${METHOD_LIST[*]}"
echo "Fraction    : $FRACTION"
echo "Seeds       : $SEEDS"
echo "LNDb root   : $LNDB_ROOT"
echo "Output root : $OUTPUT_ROOT"
echo "Model       : $MODEL"
echo "Fold        : $FOLD"
echo "Use TTA     : $USE_TTA"
echo "Skip exist  : $SKIP_EXISTING"
echo "Dry run     : $DRY_RUN"
echo "============================================"

for METHOD in "${METHOD_LIST[@]}"; do
    METHOD_FRAC_ROOT="$RUN_ROOT/$METHOD/$FRACTION/fold_${FOLD}"
    if [ ! -d "$METHOD_FRAC_ROOT" ]; then
        echo "WARNING: method/fraction/fold directory missing, skipping: $METHOD_FRAC_ROOT" >&2
        continue
    fi

    for SEED in $SEEDS; do
        SEED_DIR="$(normalize_seed "$SEED")"
        SEED_ROOT="$METHOD_FRAC_ROOT/$SEED_DIR"
        LIDC_RUN_ROOT="$SEED_ROOT/LIDC"

        LATEST_RUN="$(latest_valid_run "$LIDC_RUN_ROOT")"
        if [ -z "$LATEST_RUN" ]; then
            echo "WARNING: no run with best_checkpoint.json found under $LIDC_RUN_ROOT" >&2
            continue
        fi

        RUN_FOLDER="LIDC/$(basename "$LATEST_RUN")"
        EVAL_DIR="$OUTPUT_ROOT/$METHOD/$FRACTION/fold_${FOLD}/$SEED_DIR"
        EXPECTED_RESULTS_ROOT="$EVAL_DIR/results_tta_fold${FOLD}/$RUN_FOLDER"
        if ! is_truthy "$USE_TTA"; then
            EXPECTED_RESULTS_ROOT="$EVAL_DIR/results_fold${FOLD}/$RUN_FOLDER"
        fi

        echo ""
        echo "============================================================"
        echo "LNDb zero-shot external eval"
        echo "Method   : $METHOD"
        echo "Fraction : $FRACTION"
        echo "Fold     : $FOLD"
        echo "Seed     : $SEED_DIR"
        echo "Run      : $LATEST_RUN"
        echo "Eval dir : $EVAL_DIR"
        echo "============================================================"

        if is_truthy "$SKIP_EXISTING" && [ -f "$EXPECTED_RESULTS_ROOT/results.csv" ]; then
            echo "  [OK] LNDb results already exist, skipping: $EXPECTED_RESULTS_ROOT/results.csv"
            continue
        fi

        CMD=(
            python scripts/main_predict.py
            --run_dir "$SEED_ROOT"
            --run_folder "$RUN_FOLDER"
            --output_dir "$EVAL_DIR"
            --fold "$FOLD"
            --eval_dataset LNDB
            --data_root "$LNDB_ROOT"
        )
        if is_truthy "$USE_TTA"; then
            CMD+=(--use_tta)
        fi

        printf '  Command:'
        printf ' %q' "${CMD[@]}"
        printf '\n'

        if is_truthy "$DRY_RUN"; then
            continue
        fi
        "${CMD[@]}"
    done
done

if is_truthy "$DRY_RUN"; then
    echo "Dry run complete; skipping aggregation."
    exit 0
fi

echo ""
echo "============================================"
echo ">>> Aggregating LNDb external zero-shot results..."
python scripts/analysis/aggregate_results.py \
    --dir "$OUTPUT_ROOT" \
    --output "$OUTPUT_ROOT/summary_lndb_finetune_comparison_MST_4096_bs16_ln_withdino_frac025" \
    || echo "WARNING: aggregate_results.py failed (non-critical)"
echo "============================================"
echo "  LNDb external zero-shot evaluation completed! $(date)"
echo "============================================"
