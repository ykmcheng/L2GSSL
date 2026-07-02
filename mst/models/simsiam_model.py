import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from .base_model import BasicClassifier
from mst.models.dino import DinoV2ClassifierSlice
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.optim as optim


@torch.no_grad()
def extract_features_cls(model, loader, device='cuda'):

    model.eval()
    feats, labels = [], []
    for batch in loader:
        # 你的 dataset_3d_* 類通常是回傳 dict：{'image': Tensor, 'label': int/long, ...}
        x = batch.get('source') if isinstance(batch, dict) else batch[0]
        y = batch.get('target') if isinstance(batch, dict) else batch[1]
        x = x.to(device, non_blocking=True).float()   # [B, C, D, H, W] 或 [B, 1, D, H, W]
        # 這裡不傳 padding mask（視你的 dataset 是否需要），先用 None
        z = model.encode(x, src_key_padding_mask=None)  # [B, E]  (使用你已提供的 encode()) 
        feats.append(F.normalize(z, dim=1).cpu())  # kNN 用 cosine → 先 L2 normalize
        labels.append(y.cpu())
    feats = torch.cat(feats, dim=0)
    labels = torch.cat(labels, dim=0).long()
    return feats, labels

@torch.no_grad()
def knn_predict(query_feats, bank_feats, bank_labels, k=20, T=0.07, num_classes=None, normalize=True, thresh=0.5):

    device = query_feats.device
    bank_feats = bank_feats.to(device)
    bank_labels = bank_labels.to(device)

    # 1) cosine 相似度
    if normalize:
        query_feats = F.normalize(query_feats, dim=1)
        bank_feats  = F.normalize(bank_feats,  dim=1)
    sim = query_feats @ bank_feats.t()               

    # 2) 取前 k 個鄰居 + 溫度加權
    vals, idx_topk = sim.topk(k=k, dim=1)         
    weights = torch.exp(vals / T)                   
    Z = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)


    if bank_labels.ndim == 1:
        # ---- 單一類別（分類 id）----
        if num_classes is None:
            num_classes = int(bank_labels.max().item() + 1)
        neigh_labels = bank_labels[idx_topk].long()     
        # one-hot 再加權平均
        one_hot = F.one_hot(neigh_labels, num_classes=num_classes).float()   
        class_scores = (one_hot * weights.unsqueeze(-1)).sum(dim=1) / Z   
        preds = class_scores.argmax(dim=1)                                 
        return preds  

    else:
        # ---- 多標籤（multi-hot 向量）----
        neigh_labels = bank_labels[idx_topk]         
        pred_probs = (neigh_labels * weights.unsqueeze(-1)).sum(dim=1) / Z  
        return pred_probs

@torch.no_grad()
def knn_eval(model, loader_bank, loader_query, k=20, T=0.07, device='cuda', thresh=0.5):
    bank_feats, bank_labels   = extract_features_cls(model, loader_bank, device=device)
    query_feats, query_labels = extract_features_cls(model, loader_query, device=device)

    if bank_labels.ndim == 1:
        # 單一類別
        num_classes = int(max(bank_labels.max(), query_labels.max()).item() + 1)
        preds = knn_predict(query_feats, bank_feats, bank_labels, k=k, T=T, num_classes=num_classes, normalize=True)
        top1 = (preds.to(query_labels.device) == query_labels).float().mean().item()
        return top1
    else:
        # 多標籤
        pred_probs = knn_predict(query_feats, bank_feats, bank_labels, k=k, T=T, normalize=True)
        pred_hard  = (pred_probs >= thresh).float()
        y_true = query_labels.float().to(pred_hard.device)

        tp = (pred_hard * y_true).sum(dim=1)
        fp = (pred_hard * (1 - y_true)).sum(dim=1)
        fn = ((1 - pred_hard) * y_true).sum(dim=1)
        f1 = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        return f1.mean().item()


# ------------- SimSiam loss components (used by main_pretrain.py) -------------
def neg_cosine_similarity(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Negative cosine similarity between two sets of vectors."""
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p * z).sum(dim=1).mean()


class SimSiamPredictor(nn.Module):
    """2-layer MLP predictor: dim -> hidden -> dim."""
    def __init__(self, dim: int, hidden: int | None = None, norm: str = "bn"):
        super().__init__()
        if hidden is None:
            hidden = dim // 4
        if norm == "bn":
            norm_layer = nn.BatchNorm1d(hidden)
            use_bias = False
        elif norm == "ln":
            norm_layer = nn.LayerNorm(hidden)
            use_bias = True
        else:
            raise ValueError(f"Unsupported SimSiam predictor norm: {norm}")
        self.net = nn.Sequential(
            nn.Linear(dim, hidden, bias=use_bias),
            norm_layer,
            nn.ReLU(inplace=False),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


class SimSiamLoss(nn.Module):
    """
    SimSiam loss: symmetrized negative cosine similarity with stop-gradient.
    loss = 0.5 * (D(p1, sg(z2)) + D(p2, sg(z1)))
    """
    def forward(self, p1, z1, p2, z2, return_details=False):
        loss1 = neg_cosine_similarity(p1, z2.detach())
        loss2 = neg_cosine_similarity(p2, z1.detach())
        loss = 0.5 * (loss1 + loss2)
        if return_details:
            with torch.no_grad():
                cos1 = F.cosine_similarity(p1, z2.detach(), dim=1).mean()
                cos2 = F.cosine_similarity(p2, z1.detach(), dim=1).mean()
                avg_cos = 0.5 * (cos1 + cos2)
                z_std = F.normalize(z1.float(), dim=1).std(dim=0).mean()
            return {
                "loss": loss,
                "cos_sim": avg_cos,
                "z_std": z_std,
            }
        return loss