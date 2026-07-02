import argparse
from pathlib import Path
import numpy as np
import torch
import timm
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import CIFAR10, CIFAR100
from data.datamodules import DataModule
from data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from hybrid_vit.models import CLHybridViT, HybridViT3DClassifier
from torchmetrics.classification import BinaryAUROC

# metrics / plots
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    brier_score_loss,
)
import matplotlib.pyplot as plt


def load_checkpoint(model, ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return missing, unexpected


@torch.no_grad()
def eval_collect(model, loader, device, loss_fn=None):
    """Return loss, acc, probs[N,C], y[N]."""
    model.eval()
    total, correct = 0, 0
    total_loss = 0.0

    probs_list = []
    y_list = []

    for batch in loader:
        x = batch['source']
        y = batch['target']
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long() 

        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x)

        # cast to fp32 before softmax to avoid bf16/fp16 overflow ??NaN
        logits = logits.float()
        probs = torch.softmax(logits, dim=1)

        if loss_fn is not None:
            loss = loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()

        probs_list.append(probs.detach().cpu().numpy())
        y_list.append(y.detach().cpu().numpy())

    acc = correct / max(total, 1)
    avg_loss = (total_loss / max(total, 1)) if loss_fn is not None else None
    probs_all = np.concatenate(probs_list, axis=0)  # [N, C]
    y_all = np.concatenate(y_list, axis=0)          # [N]

    nan_count = np.isnan(probs_all).sum()
    if nan_count > 0:
        print(f"  ??WARNING: {nan_count} NaN values in probs! Replacing with 1/C.")
        nan_mask = np.isnan(probs_all).any(axis=1)
        probs_all[nan_mask] = 1.0 / probs_all.shape[1]

    return avg_loss, acc, probs_all, y_all


def to_onehot(y: np.ndarray, num_classes: int) -> np.ndarray:
    oh = np.zeros((y.shape[0], num_classes), dtype=np.int32)
    oh[np.arange(y.shape[0]), y] = 1
    return oh


def save_micro_roc_pr(y_true_oh: np.ndarray, y_score: np.ndarray, out_dir: Path):
    # Micro ROC
    fpr, tpr, _ = roc_curve(y_true_oh.ravel(), y_score.ravel())
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Micro-average ROC")
    plt.grid(True)
    plt.savefig(out_dir / "roc_micro.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Micro PR
    prec, rec, _ = precision_recall_curve(y_true_oh.ravel(), y_score.ravel())
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Micro-average Precision-Recall")
    plt.grid(True)
    plt.savefig(out_dir / "pr_micro.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_confidence_hist(probs: np.ndarray, y_true: np.ndarray, out_dir: Path):
    top1 = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    ok = (top1 == y_true)

    plt.figure()
    plt.hist(conf[ok], bins=50, alpha=0.7, label="correct")
    plt.hist(conf[~ok], bins=50, alpha=0.7, label="wrong")
    plt.xlabel("Top-1 confidence")
    plt.ylabel("Count")
    plt.title("Confidence histogram")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "confidence_hist.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_confusion_topk(y_true: np.ndarray, y_pred: np.ndarray, out_dir: Path, topk: int = 50):
    """
    ImageNet 1000x1000 confusion matrixå¤ªå¤§æ²æ?ç¾©ï??ªç«?ºãval ?ºç¾?å¤ç? top-K é¡ãã?    """
    vals, counts = np.unique(y_true, return_counts=True)
    top_classes = vals[np.argsort(-counts)[:topk]]

    mask = np.isin(y_true, top_classes)
    yt = y_true[mask]
    yp = y_pred[mask]

    mapping = {c: i for i, c in enumerate(top_classes)}
    yt_m = np.array([mapping[c] for c in yt], dtype=np.int32)
    yp_m = np.array([mapping[c] for c in yp], dtype=np.int32)

    cm = confusion_matrix(yt_m, yp_m, labels=np.arange(len(top_classes)))

    plt.figure(figsize=(10, 10))
    plt.imshow(cm, aspect="auto")
    plt.title(f"Confusion Matrix (Top-{topk} classes in split)")
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.colorbar()
    plt.savefig(out_dir / f"cm_top{topk}.png", dpi=200, bbox_inches="tight")
    plt.close()


def safe_auc_macro_ovr(y_oh: np.ndarray, probs: np.ndarray):
    """
    ?¥ä??è??æ¯å­é?ï¼æ?äºé??¥å¨ y æ²åº?¾ï?macro AUC ?¯è½??ValueError??    ?è£¡å®å¨?ç?ï¼å??å¤±?å°±?å³ None??    """
    try:
        return roc_auc_score(y_oh, probs, average="macro", multi_class="ovr")
    except ValueError:
        return None

def calculate_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculate Expected Calibration Error (ECE).
    probs: [N, C] array of predicted probabilities.
    y_true: [N] array of true class indices.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.astype(float).mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece

def calculate_brier_score(y_oh: np.ndarray, probs: np.ndarray) -> float:
    """
    Calculate Brier Score. 
    It is the mean squared difference between predicted probabilities and one-hot true labels.
    """
    return np.mean(np.sum((probs - y_oh)**2, axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="path to last.pth (contains model state_dict)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default="./eval_out")
    parser.add_argument("--data_root", type=str, default="/data/LIDC-IDRI/", help="LIDC root containing preprocessed/splits/split.csv")
    parser.add_argument("--fold", type=int, default=0, help="LIDC fold to evaluate")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="LIDC split to evaluate")
    parser.add_argument("--cm_topk", type=int, default=10, help="top-K classes to plot confusion matrix")
    parser.add_argument("--probe_level", type=str, default="vit", choices=["vit", "cnn"],
        help="Which features to evaluate: 'vit' (default) or 'cnn'")
    parser.add_argument("--mask_cnn", action="store_true",
        help="Zero out CNN features before ViT (branch masking experiment)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # val_tf = T.Compose([
    #     T.Resize(256),
    #     T.CenterCrop(224),
    #     T.ToTensor(),
    #     T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # ])
    # ds_val = CIFAR100(root="./data", train=False, download=True, transform=val_tf)

    ds_test = LIDC_Dataset3D(
        path_root=args.data_root,
        fold=args.fold,
        split=args.split,
        transform=None,             
        image_resize=None,
        to_tensor=True,  
    )

    def collate_source_target(batch):
        """Only collate 'source' and 'target', ignore other keys that may be inconsistent."""
        sources = torch.stack([b['source'] for b in batch])
        targets = torch.tensor([b['target'] for b in batch])
        return {'source': sources, 'target': targets}

    loader = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_source_target,
    )

    # model = timm.create_model("maxvit_tiny_rw_224", pretrained=False, num_classes=100).to(device)

    num_classes = 2 
    model = HybridViT3DClassifier(num_classes=num_classes, two_steps=False,
                                  slice_agg="mean", probe_level=args.probe_level).to(device)
    if args.mask_cnn:
        model.ssl_backbone.mask_cnn = True
        print("[mask_cnn] CNN features will be zeroed out before ViT")
    missing, unexpected = load_checkpoint(model, args.ckpt, device)

    print("missing (first 20):", missing[:20])
    print("unexpected (first 20):", unexpected[:20])

    loss_fn = torch.nn.CrossEntropyLoss()
    loss, acc, probs, y = eval_collect(model, loader, device, loss_fn=loss_fn)
    print(f"split={args.split} fold={args.fold} loss={loss:.4f} acc={acc*100:.2f}%")

    C = probs.shape[1]
    y_oh = to_onehot(y, C)

    # --- AUC / AP (OvR) ---
    auc_micro = roc_auc_score(y_oh, probs, average="micro", multi_class="ovr")
    auc_macro = safe_auc_macro_ovr(y_oh, probs)

    ap_micro = average_precision_score(y_oh, probs, average="micro")
    ap_macro = average_precision_score(y_oh, probs, average="macro")

    if auc_macro is None:
        print(f"AUC-ROC micro={auc_micro:.6f} | macro=NA (some classes missing in this split)")
    else:
        print(f"AUC-ROC micro={auc_micro:.6f} | macro={auc_macro:.6f}")
    print(f"AP micro={ap_micro:.6f} | macro={ap_macro:.6f}")
    # --- ECE / Brier Score ---
    ece = calculate_ece(probs, y, n_bins=10)
    brier = calculate_brier_score(y_oh, probs)
    print(f"Expected Calibration Error (ECE) = {ece:.4f}")
    print(f"Brier Score = {brier:.4f}")

    # --- plots ---
    save_micro_roc_pr(y_oh, probs, out_dir)
    y_pred = probs.argmax(axis=1)
    save_confidence_hist(probs, y, out_dir)
    save_confusion_topk(y, y_pred, out_dir, topk=args.cm_topk)

    print("Saved plots to:", out_dir.resolve())
