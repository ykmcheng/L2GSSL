#!/bin/bash
# ============================================================
# Feature ablation analysis for LIDC finetuned vicreg_twosteps frac_1.0.
#
# Runs normal prediction and mask_slice ablation prediction using the same
# checkpoints, then summarizes AUC-ROC / confusion matrix differences.
# mask_slice in main_predict.py masks every slice containing a nodule mask.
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
METHOD=${METHOD:-"vicreg_twosteps"}
FRACTION=${FRACTION:-"frac_1.0"}
FOLD=${FOLD:-0}
SEEDS=${SEEDS:-"0 1 2"}
MODEL=${MODEL:-"DinoV2ClassifierSlice"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"./eval_feature_ablation_vicreg_twosteps_frac1"}
USE_TTA=${USE_TTA:-1}
SKIP_EXISTING=${SKIP_EXISTING:-1}
DRY_RUN=${DRY_RUN:-0}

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
        echo ""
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

run_predict() {
    local mode="$1"
    local seed_root="$2"
    local run_folder="$3"
    local eval_dir="$4"

    local result_root
    if is_truthy "$USE_TTA"; then
        result_root="$eval_dir/results_tta_fold${FOLD}/$run_folder"
    else
        result_root="$eval_dir/results_fold${FOLD}/$run_folder"
    fi

    if is_truthy "$SKIP_EXISTING" && [ -f "$result_root/results.csv" ] && [ -f "$result_root/main_predict.py.txt" ]; then
        echo "  [OK] Existing $mode results found, skipping: $result_root/results.csv"
        return 0
    fi

    CMD=(
        python scripts/main_predict.py
        --run_dir "$seed_root"
        --run_folder "$run_folder"
        --output_dir "$eval_dir"
        --fold "$FOLD"
    )
    if is_truthy "$USE_TTA"; then
        CMD+=(--use_tta)
    fi
    if [ "$mode" != "normal" ]; then
        CMD+=(--ablation_mode "$mode")
    fi

    printf '  Command:'
    printf ' %q' "${CMD[@]}"
    printf '\n'

    if is_truthy "$DRY_RUN"; then
        return 0
    fi
    "${CMD[@]}"
}

if [ ! -d "$RUN_ROOT" ]; then
    echo "Error: run root does not exist: $RUN_ROOT" >&2
    exit 1
fi

RUN_METHOD_ROOT="$RUN_ROOT/$METHOD/$FRACTION/fold_${FOLD}"
if [ ! -d "$RUN_METHOD_ROOT" ]; then
    echo "Error: method/fraction/fold directory does not exist: $RUN_METHOD_ROOT" >&2
    exit 1
fi

mkdir -p "$OUTPUT_ROOT"

echo "============================================================"
echo "  Feature Ablation: mask nodule-containing slices"
echo "============================================================"
echo "Date       : $(date)"
echo "Run root   : $RUN_ROOT"
echo "Method     : $METHOD"
echo "Fraction   : $FRACTION"
echo "Fold       : $FOLD"
echo "Seeds      : $SEEDS"
echo "Model      : $MODEL"
echo "Output root: $OUTPUT_ROOT"
echo "Use TTA    : $USE_TTA"
echo "Skip exist : $SKIP_EXISTING"
echo "Dry run    : $DRY_RUN"
echo "============================================================"

for SEED in $SEEDS; do
    SEED_DIR="$(normalize_seed "$SEED")"
    SEED_ROOT="$RUN_METHOD_ROOT/$SEED_DIR"
    LIDC_RUN_ROOT="$SEED_ROOT/LIDC"
    LATEST_RUN="$(latest_valid_run "$LIDC_RUN_ROOT")"

    if [ -z "$LATEST_RUN" ]; then
        echo "WARNING: no run with best_checkpoint.json found under $LIDC_RUN_ROOT" >&2
        continue
    fi

    RUN_FOLDER="LIDC/$(basename "$LATEST_RUN")"

    echo ""
    echo "============================================================"
    echo "Seed      : $SEED_DIR"
    echo "Run       : $LATEST_RUN"
    echo "Run folder: $RUN_FOLDER"
    echo "============================================================"

    NORMAL_EVAL_DIR="$OUTPUT_ROOT/normal/$METHOD/$FRACTION/fold_${FOLD}/$SEED_DIR"
    MASK_EVAL_DIR="$OUTPUT_ROOT/mask_slice/$METHOD/$FRACTION/fold_${FOLD}/$SEED_DIR"

    echo ">>> Normal prediction"
    run_predict normal "$SEED_ROOT" "$RUN_FOLDER" "$NORMAL_EVAL_DIR"

    echo ">>> Mask-slice feature ablation prediction"
    run_predict mask_slice "$SEED_ROOT" "$RUN_FOLDER" "$MASK_EVAL_DIR"
done

if is_truthy "$DRY_RUN"; then
    echo "Dry run complete; skipping aggregation and delta summary."
    exit 0
fi

echo ""
echo ">>> Aggregating normal predictions"
python scripts/analysis/aggregate_results.py \
    --dir "$OUTPUT_ROOT/normal" \
    --output "$OUTPUT_ROOT/summary_normal" \
    || echo "WARNING: aggregate normal failed (non-critical)"

echo ""
echo ">>> Aggregating mask_slice ablation predictions"
python scripts/analysis/aggregate_results.py \
    --dir "$OUTPUT_ROOT/mask_slice" \
    --output "$OUTPUT_ROOT/summary_mask_slice" \
    || echo "WARNING: aggregate mask_slice failed (non-critical)"

echo ""
echo ">>> Writing feature-ablation delta summary"
python - "$OUTPUT_ROOT" <<'PYDELTA'
import csv
import re
import sys
from pathlib import Path
from statistics import mean, stdev

root = Path(sys.argv[1])

metric_patterns = {
    "auc_roc": r"AUC-ROC:\s+([0-9.]+)",
    "ap": r"PR-AUC \(AP\):\s+([0-9.]+)",
    "acc_05": r"ACC \(threshold=0.5\):\s+([0-9.]+)",
    "acc_opt": r"ACC \(optimal\):\s+([0-9.]+)",
    "ece": r"ECE:\s+([0-9.]+)",
    "brier": r"Brier Score:\s+([0-9.]+)",
}
cm_pattern = re.compile(r"TN=\s*(\d+).*?FP=\s*(\d+).*?\n\s*FN=\s*(\d+).*?TP=\s*(\d+)", re.S)

def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    out = {"log_path": str(path)}
    for key, pattern in metric_patterns.items():
        m = re.search(pattern, text)
        out[key] = float(m.group(1)) if m else None
    cm = cm_pattern.search(text)
    if cm:
        out.update({"tn": int(cm.group(1)), "fp": int(cm.group(2)), "fn": int(cm.group(3)), "tp": int(cm.group(4))})
    else:
        out.update({"tn": None, "fp": None, "fn": None, "tp": None})
    return out

def find_logs(mode: str) -> dict[str, Path]:
    logs = {}
    for path in (root / mode).rglob("main_predict.py.txt"):
        parts = path.parts
        seed = next((p for p in parts if p.startswith("seed_")), None)
        if seed is None:
            continue
        logs[seed] = path
    return logs

normal_logs = find_logs("normal")
mask_logs = find_logs("mask_slice")
seeds = sorted(set(normal_logs) & set(mask_logs), key=lambda s: int(s.replace("seed_", "")))
rows = []
for seed in seeds:
    n = parse_log(normal_logs[seed])
    m = parse_log(mask_logs[seed])
    row = {"seed": seed}
    for key in ["auc_roc", "ap", "acc_05", "acc_opt", "ece", "brier", "tn", "fp", "fn", "tp"]:
        row[f"normal_{key}"] = n[key]
        row[f"mask_slice_{key}"] = m[key]
        if isinstance(n[key], (int, float)) and isinstance(m[key], (int, float)):
            row[f"delta_{key}"] = m[key] - n[key]
        else:
            row[f"delta_{key}"] = None
    row["normal_log"] = n["log_path"]
    row["mask_slice_log"] = m["log_path"]
    rows.append(row)

csv_path = root / "feature_ablation_delta.csv"
fieldnames = sorted({k for row in rows for k in row})
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

md_path = root / "feature_ablation_delta.md"
with md_path.open("w", encoding="utf-8") as f:
    f.write("# Feature Ablation Delta Summary\n\n")
    f.write("Mode: `mask_slice - normal`. Negative AUC delta means masking nodule-containing slices reduced performance.\n\n")
    f.write(f"Runs paired by seed: {len(rows)}\n\n")
    if rows:
        for key in ["auc_roc", "ap", "acc_05", "acc_opt", "ece", "brier"]:
            vals = [row[f"delta_{key}"] for row in rows if isinstance(row.get(f"delta_{key}"), (int, float))]
            if vals:
                sd = stdev(vals) if len(vals) > 1 else 0.0
                f.write(f"- delta_{key}: {mean(vals):.4f} +/- {sd:.4f}\n")
        f.write("\n## Per Seed\n\n")
        cols = ["seed", "normal_auc_roc", "mask_slice_auc_roc", "delta_auc_roc", "normal_tn", "normal_fp", "normal_fn", "normal_tp", "mask_slice_tn", "mask_slice_fp", "mask_slice_fn", "mask_slice_tp"]
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for row in rows:
            vals = []
            for col in cols:
                v = row.get(col, "")
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            f.write("| " + " | ".join(vals) + " |\n")

print(f"Saved: {csv_path}")
print(f"Saved: {md_path}")
PYDELTA

echo ""
echo "============================================================"
echo "  Feature ablation analysis completed. $(date)"
echo "  Output: $OUTPUT_ROOT"
echo "============================================================"
