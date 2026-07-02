"""Downstream classifier for VoCo-inspired 3D SwinUNETR backbones."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from mst.models.base_model import BasicClassifier

from .model import OriginalVoCoSwinEncoder


def _parse_size(size):
    if isinstance(size, str):
        return tuple(int(x.strip()) for x in size.split(","))
    return tuple(int(x) for x in size)


class VoCoSwinClassifier(BasicClassifier):
    """Binary LIDC classifier using a VoCo 3D SwinUNETR/SwinViT trunk."""

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 2,
        feature_size: int = 48,
        projection_dim: int = 2048,
        model_input_size=(64, 64, 64),
        use_checkpoint: bool = True,
        dropout_path_rate: float = 0.0,
        freeze_mode: str = "none",
        diff_lr: bool = True,
        backbone_lr: float | None = None,
        head_lr: float | None = None,
        optimizer_kwargs=None,
        loss_kwargs=None,
        **kwargs,
    ):
        optimizer_kwargs = optimizer_kwargs or {"lr": 1e-4, "weight_decay": 1e-2}
        loss_kwargs = loss_kwargs or {}
        kwargs.pop("spatial_dims", None)
        super().__init__(
            in_ch=in_ch,
            out_ch=out_ch,
            spatial_dims=3,
            optimizer_kwargs=optimizer_kwargs,
            loss_kwargs=loss_kwargs,
            **kwargs,
        )
        self.model_input_size = _parse_size(model_input_size)
        self.feature_size = feature_size
        self.diff_lr = diff_lr
        base_lr = optimizer_kwargs.get("lr", 1e-4)
        self.backbone_lr = backbone_lr if backbone_lr is not None else base_lr * 0.1
        self.head_lr = head_lr if head_lr is not None else base_lr
        self.wd = optimizer_kwargs.get("weight_decay", 1e-2)

        self.backbone = OriginalVoCoSwinEncoder(
            in_channels=in_ch,
            feature_size=feature_size,
            spatial_dims=3,
            dropout_path_rate=dropout_path_rate,
            use_checkpoint=use_checkpoint,
            projection_dim=projection_dim,
        )
        self.linear = nn.Linear(24 * feature_size, out_ch)
        self.apply_freeze(freeze_mode)

    def apply_freeze(self, freeze_mode: str):
        if freeze_mode not in {"none", "backbone"}:
            raise ValueError(f"Unknown freeze_mode={freeze_mode!r}. Use 'none' or 'backbone'.")
        if freeze_mode == "backbone":
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
        self.freeze_mode = freeze_mode
        n_all = sum(p.numel() for p in self.parameters())
        n_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[VoCo freeze] mode={freeze_mode} | trainable={n_tr}/{n_all} ({n_tr / max(n_all, 1):.1%})")

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "freeze_mode", "none") == "backbone":
            self.backbone.eval()
        return self

    def forward_features(self, source):
        x = source.to(self.device)
        if tuple(x.shape[2:]) != tuple(self.model_input_size):
            x = F.interpolate(x, size=self.model_input_size, mode="trilinear", align_corners=False)
        return self.backbone.forward_features(x)

    def forward(self, source, **kwargs):
        feats = self.forward_features(source)
        return self.linear(feats)

    def configure_optimizers(self):
        if not self.diff_lr:
            return super().configure_optimizers()

        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.linear.parameters() if p.requires_grad]
        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": self.backbone_lr, "weight_decay": self.wd})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.head_lr, "weight_decay": self.wd})

        extra = dict(self.optimizer_kwargs)
        extra.pop("lr", None)
        extra.pop("weight_decay", None)
        opt = self.optimizer(param_groups, **extra)
        if self.lr_scheduler is not None:
            sch = self.lr_scheduler(opt, **self.lr_scheduler_kwargs)
            return [opt], [{"scheduler": sch, "interval": "step", "frequency": 1}]
        return [opt]

    def on_fit_start(self):
        opt = self.trainer.optimizers[0]
        for i, pg in enumerate(opt.param_groups):
            self.print(f"pg{i}: n={len(pg['params'])}, lr={pg['lr']}, wd={pg.get('weight_decay', None)}")

    @staticmethod
    def _unwrap_state_dict(payload):
        if isinstance(payload, dict):
            for key in ("state_dict", "model", "network", "net"):
                if key in payload and isinstance(payload[key], dict):
                    return payload[key]
        return payload

    @staticmethod
    def _normalize_backbone_key(key: str) -> str:
        for prefix in (
            "backbone.",
            "student.",
            "student_backbone.",
            "module.backbone.",
            "module.student.",
            "model.backbone.",
        ):
            if key.startswith(prefix):
                return key[len(prefix):]
        return key

    def load_backbone_from_ckpt(self, ckpt_path: str, map_location="cpu"):
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        state = self._unwrap_state_dict(payload)
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported checkpoint format: {type(state)!r}")

        target = self.backbone.state_dict()
        loadable = {}
        skipped_missing = []
        skipped_shape = []
        for raw_key, value in state.items():
            if not torch.is_tensor(value):
                continue
            key = self._normalize_backbone_key(raw_key)
            if key.startswith("proj_head."):
                continue
            if key not in target:
                skipped_missing.append(raw_key)
                continue
            if tuple(value.shape) != tuple(target[key].shape):
                skipped_shape.append((raw_key, tuple(value.shape), tuple(target[key].shape)))
                continue
            loadable[key] = value

        if not loadable:
            raise RuntimeError(
                f"Loaded 0 VoCo backbone keys from {ckpt_path}. "
                f"missing_sample={skipped_missing[:8]} shape_sample={skipped_shape[:4]}"
            )
        missing, unexpected = self.backbone.load_state_dict(loadable, strict=False)
        report = {
            "loaded": len(loadable),
            "loaded_sample": list(loadable.keys())[:12],
            "skipped_missing": len(skipped_missing),
            "skipped_shape": len(skipped_shape),
            "missing_after_partial_load": len(missing),
            "unexpected_after_partial_load": len(unexpected),
        }
        print(
            "[VoCo backbone load] "
            f"loaded={report['loaded']} skipped_missing={report['skipped_missing']} "
            f"skipped_shape={report['skipped_shape']} missing_after={report['missing_after_partial_load']}"
        )
        print(f"[VoCo backbone load] sample={report['loaded_sample']}")
        return report
