#!/usr/bin/env python3
"""Predict/evaluate a VoCo downstream classifier."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix
from tqdm import tqdm

from data.datamodules import DataModule
from data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from baselines.voco.downstream import VoCoSwinClassifier
from mst.utils.roc_curve import cm2acc, cm2x, plot_roc_curve
from train_utils import get_dataset


def _uid_from_batch(batch):
    uid = batch.get("uid", "")
    if isinstance(uid, (list, tuple)):
        return str(uid[0])
    if torch.is_tensor(uid):
        return str(uid.item())
    return str(uid)


def predict_probs(model, source, use_tta=False):
    with torch.no_grad():
        pred = torch.softmax(model(source), dim=-1)
        if use_tta:
            for flip_dim in [(2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]:
                pred = pred + torch.softmax(model(torch.flip(source, flip_dim)), dim=-1)
            pred = pred / 8.0
    return pred


def safe_p_value(y_true, y_score):
    try:
        pos_probs = np.asarray(y_score)[np.asarray(y_true) == 1]
        neg_probs = np.asarray(y_score)[np.asarray(y_true) == 0]
        if len(pos_probs) > 0 and len(neg_probs) > 0:
            _, p_value = mannwhitneyu(pos_probs, neg_probs, alternative="greater")
            return float(p_value)
    except Exception:
        pass
    return 1.0


def compute_ece(y_true, y_score, n_bins=10):
    confidences = np.maximum(y_score, 1 - y_score)
    predictions = (y_score >= 0.5).astype(int)
    accuracies = (predictions == y_true).astype(float)
    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > boundaries[i]) & (confidences <= boundaries[i + 1])
        prop = in_bin.mean()
        if prop > 0:
            ece += abs(confidences[in_bin].mean() - accuracies[in_bin].mean()) * prop
    return float(ece)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a VoCo downstream classifier")
    parser.add_argument("--run_dir", default="./runs_voco_downstream_lidc", type=str)
    parser.add_argument("--run_folder", required=True, type=str)
    parser.add_argument("--output_dir", default="./", type=str)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "ssl", "pretrain"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--use_tta", action="store_true")
    parser.add_argument("--eval_dataset", type=str, default="LIDC", choices=["LIDC", "LNDB"])
    args = parser.parse_args()

    use_tta = args.use_tta
    run_folder = Path(args.run_folder)
    path_run = Path(args.run_dir) / run_folder
    if not path_run.exists():
        raise FileNotFoundError(f"Run folder does not exist: {path_run}")

    results_folder = "results_tta" if use_tta else "results"
    if args.split != "test":
        results_folder += f"_{args.split}"
    results_folder += f"_fold{args.fold}"
    path_out = Path(args.output_dir) / results_folder / run_folder
    path_out.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(path_out / f"{Path(__file__).name}.txt", mode="w"))

    if args.eval_dataset == "LNDB":
        if args.data_root is None:
            raise ValueError("--data_root is required when --eval_dataset LNDB")
        ds_test = LIDC_Dataset3D(path_root=args.data_root, fold=args.fold, split=args.split)
    else:
        dataset_kwargs = {}
        if args.data_root is not None:
            dataset_kwargs["path_root"] = args.data_root
        ds_test = get_dataset(name="LIDC", fold=args.fold, split=args.split, **dataset_kwargs)

    dm = DataModule(ds_test=ds_test, batch_size=1, num_workers=16, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    model = VoCoSwinClassifier.load_best_checkpoint(path_run)
    model.to(device)
    model.eval()

    rows = []
    for batch in tqdm(dm.test_dataloader()):
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"]
        pred = predict_probs(model, source, use_tta=use_tta).cpu()
        pred_binary = torch.argmax(pred, dim=1)
        prob_pos = pred[:, 1]
        uid = _uid_from_batch(batch)
        rows.extend([
            {
                "UID": uid,
                "GT": int(target[b].item()),
                "NN": int(pred_binary[b].item()),
                "NN_pred": float(prob_pos[b].item()),
            }
            for b in range(target.shape[0])
        ])

    df = pd.DataFrame(rows)
    df.to_csv(path_out / "results.csv", index=False)

    y_true = np.asarray(df["GT"], dtype=int)
    y_score = np.asarray(df["NN_pred"], dtype=float)
    y_pred = np.asarray(df["NN"], dtype=int)
    n = len(df)

    acc_raw = accuracy_score(y_true, y_pred)
    cm_raw = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm_raw.ravel()

    fontdict = {"fontsize": 10, "fontweight": "bold"}
    fig, axis = plt.subplots(ncols=1, nrows=1, figsize=(6, 6))
    tprs, fprs, auc_val, thrs, opt_idx, cm_opt = plot_roc_curve(y_true, y_score, axis, fontdict=fontdict)
    fig.tight_layout()
    fig.savefig(path_out / "roc.png", dpi=300)
    plt.close(fig)

    p_value = safe_p_value(y_true, y_score)
    acc_opt = cm2acc(cm_opt)
    _, _, sens, spec = cm2x(cm_opt)
    df_cm = pd.DataFrame(data=cm_opt, columns=["Pred Neg", "Pred Pos"], index=["True Neg", "True Pos"])
    fig, axis = plt.subplots(1, 1, figsize=(4, 4))
    sns.heatmap(df_cm, ax=axis, cbar=False, fmt="d", annot=True)
    axis.set_title(f"Confusion Matrix ACC={acc_opt:.2f}", fontdict=fontdict)
    axis.set_xlabel("Prediction", fontdict=fontdict)
    axis.set_ylabel("Ground Truth", fontdict=fontdict)
    fig.tight_layout()
    fig.savefig(path_out / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    pr_auc = average_precision_score(y_true, y_score)
    ece = compute_ece(y_true, y_score)
    brier_score = float(np.mean((y_score - y_true) ** 2))
    n_pos = int(np.sum(y_true))
    n_neg = int(n - n_pos)

    sep = "=" * 60
    sep_thin = "-" * 60
    summary_lines = [
        "",
        sep,
        "  VoCo Evaluation Results",
        sep,
        f"  Dataset:       {args.eval_dataset}",
        "  Model:         VoCoSwinClassifier",
        f"  Test samples:  {n}  (Pos={n_pos}, Neg={n_neg})",
        f"  TTA:           {'ON' if use_tta else 'OFF'}",
        sep_thin,
        "  Classification Metrics",
        sep_thin,
        f"  AUC-ROC:           {auc_val:.4f} (p-value: {p_value:.4e})",
        f"  PR-AUC (AP):       {pr_auc:.4f}",
        f"  ACC (threshold=0.5):   {acc_raw:.4f}",
        f"  ACC (optimal):     {acc_opt:.4f}",
        f"  Sensitivity:       {sens:.4f}",
        f"  Specificity:       {spec:.4f}",
        sep_thin,
        "  Calibration Metrics",
        sep_thin,
        f"  ECE:               {ece:.4f}",
        f"  Brier Score:       {brier_score:.4f}",
        sep_thin,
        "  Confusion Matrix (threshold=0.5):",
        f"    TN={tn:>5} ({tn / max(n, 1) * 100:5.1f}%)    FP={fp:>5} ({fp / max(n, 1) * 100:5.1f}%)",
        f"    FN={fn:>5} ({fn / max(n, 1) * 100:5.1f}%)    TP={tp:>5} ({tp / max(n, 1) * 100:5.1f}%)",
        "",
        "  Confusion Matrix (optimal threshold):",
        f"    {cm_opt}",
        sep,
        f"  Results saved to: {path_out}",
        sep,
        "",
    ]
    logger.info("\n".join(summary_lines))


if __name__ == "__main__":
    main()
