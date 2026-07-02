"""VoCo-inspired 3D model components for LIDC nodule-crop pretraining.

This module keeps the 3D SwinUNETR/SwinViT student-teacher VoCo loss family,
but the paired dataset now uses LIDC nodule crops for input-matched comparison.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import UnetrBasicBlock
from monai.networks.nets.swin_unetr import SwinTransformer as SwinViT
from monai.utils import ensure_tuple_rep


class VoCoProjectionHead(nn.Module):
    """VoCo-style 3-layer projection head."""

    def __init__(self, in_dim: int = 1152, hidden_dim: int = 2048, out_dim: int = 2048):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.layer3 = nn.Linear(hidden_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, x):
        if not torch.is_tensor(x):
            x = x[-1]
        if x.ndim == 5:
            b = x.size(0)
            x = F.adaptive_avg_pool3d(x, (1, 1, 1)).view(b, -1)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)


class OriginalVoCoSwinEncoder(nn.Module):
    """3D SwinUNETR-style encoder used by the VoCo-inspired baseline."""

    def __init__(
        self,
        in_channels: int = 1,
        feature_size: int = 48,
        spatial_dims: int = 3,
        dropout_path_rate: float = 0.0,
        use_checkpoint: bool = True,
        projection_dim: int = 2048,
    ):
        super().__init__()
        patch_size = ensure_tuple_rep(2, spatial_dims)
        window_size = ensure_tuple_rep(7, spatial_dims)
        self.swinViT = SwinViT(
            in_chans=in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=dropout_path_rate,
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            use_v2=True,
        )
        norm_name = "instance"
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=feature_size,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=2 * feature_size,
            out_channels=2 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=4 * feature_size,
            out_channels=4 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        self.encoder10 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=16 * feature_size,
            out_channels=16 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=True,
        )
        self.proj_head = VoCoProjectionHead(
            in_dim=24 * feature_size,
            hidden_dim=projection_dim,
            out_dim=projection_dim,
        )

    @staticmethod
    def _pool_and_concat(encs):
        b = encs[0].size(0)
        outs = [F.adaptive_avg_pool3d(enc, (1, 1, 1)).view(b, -1) for enc in encs]
        return torch.cat(outs, dim=1)

    def forward_features(self, x):
        b = x.size(0)
        hidden_states_out = self.swinViT(x)
        enc0 = self.encoder1(x)
        enc1 = self.encoder2(hidden_states_out[0])
        enc2 = self.encoder3(hidden_states_out[1])
        enc3 = self.encoder4(hidden_states_out[2])
        dec4 = self.encoder10(hidden_states_out[4])
        pooled = self._pool_and_concat([enc0, enc1, enc2, enc3, dec4])
        return pooled.view(b, -1)

    def forward(self, x):
        return self.proj_head(self.forward_features(x))


def online_assign(feats: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
    """Cosine assignment with ReLU, matching official VoCo."""
    assert feats.size(1) == bases.size(1), (feats.size(), bases.size())
    logits = F.cosine_similarity(feats[:, None, :], bases[None, :, :], dim=2)
    return F.relu(logits)


def regularization_loss(bases: torch.Tensor) -> torch.Tensor:
    """Pairwise base-crop discrepancy regularization."""
    k = bases.size(0)
    if k < 2:
        return bases.new_tensor(0.0)
    loss_all = bases.new_tensor(0.0)
    num = 0
    for i in range(k - 1):
        for j in range(i + 1, k):
            num += 1
            sim = F.cosine_similarity(bases[i].unsqueeze(0), bases[j].unsqueeze(0).detach(), dim=1)
            loss_all = loss_all + F.relu(sim).pow(2).mean()
    return loss_all / max(num, 1)


def ce_loss(labels: torch.Tensor, logits: torch.Tensor):
    """VoCo-style positive/negative assignment loss."""
    labels = labels.to(dtype=logits.dtype)
    pos_dis = torch.abs(labels - logits)
    pos_loss = -labels * torch.log(1 - pos_dis.clamp(max=1 - 1e-6) + 1e-6)
    pos_loss = pos_loss.sum() / (labels.sum() + 1e-6)

    neg_lab = (labels == 0).to(dtype=logits.dtype)
    neg_loss = neg_lab * logits.pow(2)
    neg_loss = neg_loss.sum() / (neg_lab.sum() + 1e-6)
    return pos_loss, neg_loss


class OriginalVoCoHead(nn.Module):
    """VoCo-inspired 3D student/EMA-teacher head."""

    def __init__(
        self,
        in_channels: int = 1,
        feature_size: int = 48,
        spatial_dims: int = 3,
        dropout_path_rate: float = 0.0,
        use_checkpoint: bool = True,
        projection_dim: int = 2048,
        momentum: float = 0.9,
    ):
        super().__init__()
        self.student = OriginalVoCoSwinEncoder(
            in_channels=in_channels,
            feature_size=feature_size,
            spatial_dims=spatial_dims,
            dropout_path_rate=dropout_path_rate,
            use_checkpoint=use_checkpoint,
            projection_dim=projection_dim,
        )
        self.teacher = OriginalVoCoSwinEncoder(
            in_channels=in_channels,
            feature_size=feature_size,
            spatial_dims=spatial_dims,
            dropout_path_rate=dropout_path_rate,
            use_checkpoint=use_checkpoint,
            projection_dim=projection_dim,
        )
        self.momentum = momentum
        self._copy_student_to_teacher()
        for p in self.teacher.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def _copy_student_to_teacher(self):
        for p_s, p_t in zip(self.student.parameters(), self.teacher.parameters()):
            p_t.data.copy_(p_s.data)

    @torch.no_grad()
    def update_teacher(self):
        for p_s, p_t in zip(self.student.parameters(), self.teacher.parameters()):
            p_t.data.mul_(self.momentum).add_(p_s.data, alpha=1.0 - self.momentum)

    @staticmethod
    def _unwrap_checkpoint_state(ckpt):
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model", "network", "net"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    return ckpt[key]
        return ckpt

    @staticmethod
    def _normalize_monai_key(key: str) -> str:
        for prefix in ("module.", "model.", "network.", "net.", "backbone.", "student."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        key = key.replace("swin_vit", "swinViT")
        swin_root_prefixes = (
            "patch_embed.",
            "layers1.",
            "layers2.",
            "layers3.",
            "layers4.",
            "layers5.",
            "norm.",
        )
        if key.startswith(swin_root_prefixes):
            key = "swinViT." + key
        return key

    @staticmethod
    def _is_backbone_key(key: str) -> bool:
        blocked = (
            "proj_head.",
            "projection_head.",
            "contrastive_head.",
            "rotation_head.",
            "reconstruction_head.",
            "decoder",
            "out.",
            "seg_head.",
        )
        return not key.startswith(blocked) and not any(part in key for part in blocked)

    def load_monai_swinunetr_pretrained(self, ckpt_path: str, map_location: str = "cpu") -> Dict[str, object]:
        """Load shape-compatible MONAI SwinUNETR/SwinViT weights into student.

        The VoCo projector is intentionally kept randomly initialized. After
        loading the student backbone, the EMA teacher is reset to the same
        weights so both branches start from an identical initialization.
        """
        ckpt = torch.load(ckpt_path, map_location=map_location)
        state = self._unwrap_checkpoint_state(ckpt)
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported MONAI checkpoint format: {type(state)!r}")

        target = self.student.state_dict()
        loadable = {}
        skipped_shape = []
        skipped_blocked = []
        skipped_missing = []

        for raw_key, value in state.items():
            if not torch.is_tensor(value):
                continue
            key = self._normalize_monai_key(raw_key)
            if not self._is_backbone_key(key):
                skipped_blocked.append(raw_key)
                continue
            if key not in target:
                skipped_missing.append(raw_key)
                continue
            if tuple(value.shape) != tuple(target[key].shape):
                skipped_shape.append((raw_key, tuple(value.shape), tuple(target[key].shape)))
                continue
            loadable[key] = value

        if not loadable:
            sample_missing = skipped_missing[:8]
            sample_shape = skipped_shape[:4]
            raise RuntimeError(
                "MONAI SwinUNETR pretrained load matched 0 keys. "
                f"Checkpoint={ckpt_path}. Missing sample={sample_missing}. "
                f"Shape mismatch sample={sample_shape}."
            )

        missing, unexpected = self.student.load_state_dict(loadable, strict=False)
        self._copy_student_to_teacher()
        return {
            "loaded": len(loadable),
            "loaded_sample": list(loadable.keys())[:12],
            "skipped_missing": len(skipped_missing),
            "skipped_missing_sample": skipped_missing[:12],
            "skipped_shape": len(skipped_shape),
            "skipped_shape_sample": skipped_shape[:8],
            "skipped_blocked": len(skipped_blocked),
            "missing_after_partial_load": len(missing),
            "unexpected_after_partial_load": len(unexpected),
        }

    def forward(self, imgs: torch.Tensor, crops: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute VoCo losses.

        Args:
            imgs: [B, sw_batch_size, 1, 64, 64, 64]
            crops: [B, 16, 1, 64, 64, 64]
            labels: [B, sw_batch_size, 16]
        """
        batch_size, sw_size = labels.shape[:2]
        num_base = crops.shape[1]
        imgs_flat = imgs.reshape(batch_size * sw_size, *imgs.shape[2:])
        crops_flat = crops.reshape(batch_size * num_base, *crops.shape[2:])
        inputs = torch.cat([imgs_flat, crops_flat], dim=0)

        students_all = self.student(inputs)
        with torch.no_grad():
            teachers_all = self.teacher(inputs).detach()

        total_size = imgs_flat.size(0)
        x_stu_all, bases_stu_all = students_all[:total_size], students_all[total_size:]
        x_tea_all, bases_tea_all = teachers_all[:total_size], teachers_all[total_size:]

        pos = students_all.new_tensor(0.0)
        neg = students_all.new_tensor(0.0)
        base_loss = students_all.new_tensor(0.0)

        for i in range(batch_size):
            label = labels[i]
            x_stu = x_stu_all[i * sw_size:(i + 1) * sw_size]
            x_tea = x_tea_all[i * sw_size:(i + 1) * sw_size]
            bases_stu = bases_stu_all[i * num_base:(i + 1) * num_base]
            bases_tea = bases_tea_all[i * num_base:(i + 1) * num_base]

            logits1 = online_assign(x_stu, bases_tea)
            logits2 = online_assign(x_tea, bases_stu)
            logits = (logits1 + logits2) * 0.5
            pos_loss, neg_loss = ce_loss(label, logits)
            pos = pos + pos_loss
            neg = neg + neg_loss
            base_loss = base_loss + regularization_loss(bases_stu)

        pos = pos / batch_size
        neg = neg / batch_size
        base_loss = base_loss / batch_size
        loss = pos + neg + base_loss
        return {
            "loss": loss,
            "pos_loss": pos.detach(),
            "neg_loss": neg.detach(),
            "base_loss": base_loss.detach(),
        }

    def student_backbone_state_dict(self):
        return {k: v for k, v in self.student.state_dict().items() if not k.startswith("proj_head.")}

