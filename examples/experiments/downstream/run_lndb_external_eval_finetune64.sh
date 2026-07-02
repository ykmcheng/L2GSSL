#!/bin/bash
# ============================================================
# LNDb external evaluation for LIDC finetune-64 checkpoints.
#
# For each frac/seed, this script picks the newest run folder under:
#   RUN_ROOT/METHOD/frac_*/seed_*/LIDC/DinoV2ClassifierSlice_*
# that contains best_checkpoint.json, then evaluates it on LNDb data
# preprocessed into LIDC-style layout.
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

RUN_ROOT=${RUN_ROOT:-"./for_external_eval/runs_finetune_64"}
METHOD=${METHOD:-"vicreg_twosteps"}
LNDB_ROOT=${LNDB_ROOT:-"/mnt/D/ykmchen/LNDb/LIDC_style_external_test"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"./for_external_eval/eval_lndb_finetune_64"}
MODEL=${MODEL:-"DinoV2ClassifierSlice"}
FOLD=${FOLD:-0}
USE_TTA=${USE_TTA:-1}
DRY_RUN=${DRY_RUN:-0}

METHOD_ROOT="$RUN_ROOT/$METHOD"

if [ ! -d "$METHOD_ROOT" ]; then
    echo "Error: method run directory does not exist: $METHOD_ROOT" >&2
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

mkdir -p "$OUTPUT_ROOT"

echo "============================================"
echo "  LNDb External Eval: finetune-64"
echo "============================================"
echo "Date        : $(date)"
echo "Run root    : $RUN_ROOT"
echo "Method      : $METHOD"
echo "LNDb root   : $LNDB_ROOT"
echo "Output root : $OUTPUT_ROOT"
echo "Model       : $MODEL"
echo "Fold        : $FOLD"
echo "Use TTA     : $USE_TTA"
echo "Dry run     : $DRY_RUN"
echo "============================================"

normalize_frac() {
    local frac="$1"
    if [[ "$frac" == frac_* ]]; then
        echo "$frac"
    else
        echo "frac_$frac"
    fi
}

normalize_seed() {
    local seed="$1"
    if [[ "$seed" == seed_* ]]; then
        echo "$seed"
    else
        echo "seed_$seed"
    fi
}

if [ "${FRACTIONS:-}" != "" ]; then
    FRAC_DIRS=()
    for FRAC in $FRACTIONS; do
        FRAC_DIRS+=("$(normalize_frac "$FRAC")")
    done
else
    mapfile -t FRAC_DIRS < <(find "$METHOD_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'frac_*' -printf '%f\n' | sort -V)
fi

if [ "${#FRAC_DIRS[@]}" -eq 0 ]; then
    echo "Error: no fraction directories found under $METHOD_ROOT" >&2
    exit 1
fi

run_eval() {
    local lp_root="$1"
    local run_folder="$2"
    local eval_dir="$3"

    CMD=(python scripts/main_predict.py
        --run_dir "$lp_root"
        --run_folder "$run_folder"
        --output_dir "$eval_dir"
        --fold "$FOLD"
        --eval_dataset LNDB
        --data_root "$LNDB_ROOT")

    if [ "$USE_TTA" = "1" ] || [ "${USE_TTA,,}" = "true" ] || [ "${USE_TTA,,}" = "yes" ]; then
        CMD+=(--use_tta)
    fi

    echo "Command: ${CMD[*]}"
    if [ "$DRY_RUN" = "1" ] || [ "${DRY_RUN,,}" = "true" ] || [ "${DRY_RUN,,}" = "yes" ]; then
        return 0
    fi
    "${CMD[@]}"
}

for FRAC_DIR in "${FRAC_DIRS[@]}"; do
    FRAC_PATH="$METHOD_ROOT/$FRAC_DIR"
    if [ ! -d "$FRAC_PATH" ]; then
        echo "WARNING: fraction directory missing, skipping: $FRAC_PATH" >&2
        continue
    fi

    if [ "${SEEDS:-}" != "" ]; then
        SEED_DIRS=()
        for SEED in $SEEDS; do
            SEED_DIRS+=("$(normalize_seed "$SEED")")
        done
    else
        mapfile -t SEED_DIRS < <(find "$FRAC_PATH" -maxdepth 1 -mindepth 1 -type d -name 'seed_*' -printf '%f\n' | sort -V)
    fi

    for SEED_DIR in "${SEED_DIRS[@]}"; do
        SEED_PATH="$FRAC_PATH/$SEED_DIR"
        LIDC_RUN_ROOT="$SEED_PATH/LIDC"
        if [ ! -d "$LIDC_RUN_ROOT" ]; then
            echo "WARNING: seed LIDC directory missing, skipping: $LIDC_RUN_ROOT" >&2
            continue
        fi

        LATEST_RUN=""
        LATEST_MTIME=0
        while IFS= read -r -d '' CANDIDATE_RUN; do
            if [ ! -f "$CANDIDATE_RUN/best_checkpoint.json" ]; then
                continue
            fi
            MTIME=$(stat -c %Y "$CANDIDATE_RUN")
            if [ "$MTIME" -gt "$LATEST_MTIME" ]; then
                LATEST_MTIME="$MTIME"
                LATEST_RUN="$CANDIDATE_RUN"
            fi
        done < <(find "$LIDC_RUN_ROOT" -maxdepth 1 -mindepth 1 -type d -name "${MODEL}_*" -print0)

        if [ -z "$LATEST_RUN" ]; then
            echo "WARNING: no run with best_checkpoint.json found under $LIDC_RUN_ROOT" >&2
            continue
        fi

        RUN_FOLDER_NAME=$(basename "$LATEST_RUN")
        RUN_FOLDER="LIDC/$RUN_FOLDER_NAME"
        EVAL_DIR="$OUTPUT_ROOT/$METHOD/$FRAC_DIR/$SEED_DIR"

        echo ""
        echo "============================================================"
        echo "Evaluating LNDb external test"
        echo "Fraction : $FRAC_DIR"
        echo "Seed     : $SEED_DIR"
        echo "Run      : $LATEST_RUN"
        echo "Eval dir : $EVAL_DIR"
        echo "============================================================"

        run_eval "$SEED_PATH" "$RUN_FOLDER" "$EVAL_DIR"
    done
done

if [ "$DRY_RUN" = "1" ] || [ "${DRY_RUN,,}" = "true" ] || [ "${DRY_RUN,,}" = "yes" ]; then
    echo "Dry run complete; skipping aggregation."
    exit 0
fi

echo ""
echo "============================================"
echo ">>> Aggregating LNDb external evaluation results..."
python scripts/analysis/aggregate_results.py \
    --dir "$OUTPUT_ROOT" \
    --output "$OUTPUT_ROOT/summary_lndb_finetune64" \
    || echo "WARNING: aggregate_results.py failed (non-critical)"
echo "============================================"
echo "  LNDb external evaluation completed! $(date)"
echo "============================================"
