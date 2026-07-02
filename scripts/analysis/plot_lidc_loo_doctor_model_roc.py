from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def binary_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]
    positives = int(y_true_sorted.sum())
    negatives = int(len(y_true_sorted) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC requires both positive and negative samples")
    tps = np.cumsum(y_true_sorted == 1)
    fps = np.cumsum(y_true_sorted == 0)
    distinct = np.r_[np.where(np.diff(y_score_sorted))[0], len(y_true_sorted) - 1]
    return np.r_[0.0, fps[distinct] / negatives], np.r_[0.0, tps[distinct] / positives]


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    return float(np.trapezoid(tpr, fpr))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare model ROC and leave-one-out LIDC doctor ROC.")
    parser.add_argument("--loo-csv", type=Path, default=Path("scripts/lidc_test_leave_one_reader_out_ge3.csv"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval_finetune_comparison_MST_4096_bs16_ln_withdino/vicreg_twosteps/frac_1.0/fold_0"))
    parser.add_argument("--output", type=Path, default=Path("EXP_RESULT/lidc_loo_model_vs_doctor_aucroc.png"))
    parser.add_argument("--summary-csv", type=Path, default=Path("EXP_RESULT/lidc_loo_model_vs_doctor_aucroc.csv"))
    parser.add_argument(
        "--heldout-indeterminate-policy",
        choices=["exclude", "negative", "wrong"],
        default="exclude",
        help=(
            "How to handle held-out doctor malignancy=3: "
            "exclude drops these rows; negative treats them as benign; "
            "wrong treats them as the opposite of the determinate reference label."
        ),
    )
    parser.add_argument(
        "--include-heldout-indeterminate-as-negative",
        action="store_true",
        help="Backward-compatible alias for --heldout-indeterminate-policy negative.",
    )
    return parser.parse_args()


def find_result_csvs(eval_dir: Path) -> list[Path]:
    patterns = [
        "seed_*/results_tta_fold*/LIDC/*/results.csv",
        "seed_*/results_tta/LIDC/*/results.csv",
        "seed_*/results_fold*/LIDC/*/results.csv",
        "seed_*/results/LIDC/*/results.csv",
    ]
    csvs = sorted({path for pattern in patterns for path in eval_dir.glob(pattern)})
    if not csvs:
        raise FileNotFoundError(f"No results.csv under {eval_dir}")
    return csvs


def seed_from_path(path: Path) -> str:
    return next((part for part in path.parts if part.startswith("seed_")), path.parent.name)


def main() -> None:
    args = parse_args()
    loo_rows_all = read_rows(args.loo_csv)
    policy = "negative" if args.include_heldout_indeterminate_as_negative else args.heldout_indeterminate_policy

    if policy == "exclude":
        loo_rows = [r for r in loo_rows_all if str(r.get("heldout_Malignant", "")).strip() != ""]
        excluded_heldout_indeterminate = len(loo_rows_all) - len(loo_rows)
    elif policy in ("negative", "wrong"):
        loo_rows = loo_rows_all
        excluded_heldout_indeterminate = 0
    else:
        raise ValueError(f"Unsupported heldout indeterminate policy: {policy}")

    pred_paths = find_result_csvs(args.eval_dir)

    y_true = np.array([int(float(r["ref_Malignant"])) for r in loo_rows], dtype=int)
    doctor_pred_values = []
    for row, ref_label in zip(loo_rows, y_true):
        heldout_binary = str(row.get("heldout_Malignant", "")).strip()
        if heldout_binary != "":
            doctor_pred_values.append(int(float(heldout_binary)))
        elif policy == "negative":
            doctor_pred_values.append(0)
        elif policy == "wrong":
            doctor_pred_values.append(1 - int(ref_label))
        else:
            raise ValueError("Indeterminate held-out rating reached after exclude filtering")
    doctor_pred = np.array(doctor_pred_values, dtype=int)
    tp = int(((y_true == 1) & (doctor_pred == 1)).sum())
    fp = int(((y_true == 0) & (doctor_pred == 1)).sum())
    tn = int(((y_true == 0) & (doctor_pred == 0)).sum())
    fn = int(((y_true == 1) & (doctor_pred == 0)).sum())
    doctor_tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    doctor_fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    doctor_acc = (tp + tn) / len(y_true)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(
        doctor_fpr,
        doctor_tpr,
        s=130,
        marker="D",
        color="black",
        edgecolor="white",
        linewidth=0.9,
        zorder=5,
        label=f"Held-out doctors point (Sens={doctor_tpr:.3f}, FPR={doctor_fpr:.3f})",
    )
    ax.annotate(
        "Doctors",
        (doctor_fpr, doctor_tpr),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=10,
        weight="bold",
    )

    summary_rows = [{
        "source": "heldout_doctors_binary_point",
        "auc": "",
        "n": len(loo_rows),
        "sensitivity": doctor_tpr,
        "specificity": 1 - doctor_fpr,
        "fpr": doctor_fpr,
        "accuracy": doctor_acc,
        "excluded_heldout_indeterminate": excluded_heldout_indeterminate,
        "heldout_indeterminate_policy": policy,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }]
    colors = plt.cm.tab10.colors
    for i, pred_path in enumerate(pred_paths):
        seed = seed_from_path(pred_path)
        preds = {int(float(r["UID"])): float(r["NN_pred"]) for r in read_rows(pred_path)}
        missing = [r["split_uid"] for r in loo_rows if int(float(r["split_uid"])) not in preds]
        if missing:
            raise KeyError(f"{len(missing)} LOO rows are missing model predictions in {pred_path}")
        model_score = np.array([preds[int(float(r["split_uid"]))] for r in loo_rows], dtype=float)
        fpr, tpr = binary_roc_curve(y_true, model_score)
        model_auc = auc(fpr, tpr)
        summary_rows.append({"source": seed, "auc": model_auc, "n": len(loo_rows), "results_csv": str(pred_path)})
        ax.plot(fpr, tpr, lw=2, color=colors[i % len(colors)], label=f"Model {seed} (AUC={model_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("LIDC Leave-One-Reader-Out ROC")
    ax.grid(color="#dddddd")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_csv.open("w", newline="") as f:
        fieldnames = sorted({k for row in summary_rows for k in row})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"LOO rows used: {len(loo_rows)} / {len(loo_rows_all)}")
    print(f"Held-out indeterminate policy: {policy}")
    print(f"Excluded held-out indeterminate ratings: {excluded_heldout_indeterminate}")
    print(f"Doctor point: sensitivity={doctor_tpr:.6f}, specificity={1 - doctor_fpr:.6f}, fpr={doctor_fpr:.6f}, acc={doctor_acc:.6f}")
    for row in summary_rows[1:]:
        print(f"{row['source']} model AUC: {row['auc']:.6f}")
    print(f"Saved figure: {args.output}")
    print(f"Saved summary: {args.summary_csv}")


if __name__ == "__main__":
    main()
