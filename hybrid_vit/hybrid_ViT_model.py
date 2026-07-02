import torch
import torch.nn as nn
import timm
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt
from hybrid_vit.vicreg_loss import VICRegLoss, Projector



class MaxViTSplit(nn.Module):
    def __init__(self, name="maxvit_tiny_rw_224", pretrained=False,
                 use_checkpoint=False):
        super().__init__()
        self.m = timm.create_model(name, pretrained=pretrained)

        self.stem = self.m.stem
        self.stages = self.m.stages
        self.out_dim = getattr(self.m, "num_features", None)
        if self.out_dim is None:
            raise ValueError("Cannot find num_features from timm model")
        self.use_checkpoint = use_checkpoint

    def forward(self, x, stop_grad_cnn_to_vit: bool = False, mask_cnn: bool = False):
        x = self.stem(x)

        if self.use_checkpoint:
            x0 = ckpt(self.stages[0], x, use_reentrant=False)
            cnn_feat = ckpt(self.stages[1], x0, use_reentrant=False)
        else:
            x0 = self.stages[0](x)
            cnn_feat = self.stages[1](x0)

        if mask_cnn:
            vit_in = torch.zeros_like(cnn_feat)
        elif stop_grad_cnn_to_vit:
            vit_in = cnn_feat.detach()
        else:
            vit_in = cnn_feat

        if self.use_checkpoint:
            x2 = ckpt(self.stages[2], vit_in, use_reentrant=False)
            vit_feat = ckpt(self.stages[3], x2, use_reentrant=False)
        else:
            x2 = self.stages[2](vit_in)
            vit_feat = self.stages[3](x2)

        return cnn_feat, vit_feat


class CLHybridViT(nn.Module):
    def __init__(
        self, 
        name="maxvit_tiny_rw_224", 
        pretrained=False, 
        use_proj=True,
        two_steps=False, 
        loss_fn=VICRegLoss(),
        slice_agg = 'mean',
        in_ch = 1,
        proj_dim = 4096,
        use_checkpoint = False,   # gradient checkpointing to save VRAM
    ):
        super().__init__()
        self.backbone = MaxViTSplit(name, pretrained, use_checkpoint=use_checkpoint)
        self.out_dim = self.backbone.out_dim
        self.use_proj = use_proj
        self.two_steps = two_steps
        if self.use_proj:
            self.local_proj = Projector(None, proj_dim, proj_dim)
            self.global_proj = Projector(None, proj_dim, proj_dim)
        else:
            self.local_proj = None
            self.global_proj = None
        self.loss_fn = loss_fn
        self.slice_agg = slice_agg
        self.in_ch = in_ch
        self.mask_cnn = False  # set True for branch masking experiment

    def summary(self):
        print("=== CLHybridViT Summary ===")
        print(f"two_steps = {self.two_steps}")
        print(f"backbone = {self.backbone.__class__.__name__}")
        print(f"local_proj = {self.local_proj}")
        print(f"global_proj = {self.global_proj}")
        if self.two_steps:
            print("local_projector = ENABLED")
        print("global_projector = ENABLED")
        print("==========================")

    @staticmethod
    def pool2vec(feat):
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)

    def _to_3ch(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 3:
            return x
        elif x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
            return x
        else:
            raise ValueError(f"Unsupported in_ch: {x.shape[1]}")

    # transform slice features to global feature(vector) 
    def _agg_slices(self, z_slice: torch.Tensor) -> torch.Tensor:
        """
        z_slice: [B, D, E] -> [B, E]
        """
        if self.slice_agg == "mean":
            return z_slice.mean(dim=1)
        elif self.slice_agg == "max":
            return z_slice.max(dim=1).values
        else:
            raise ValueError(f"Unknown slice_agg: {self.slice_agg}")


    def forward_one(self, x: torch.Tensor):
        
        stop_grad_cnn_to_vit = bool(self.two_steps)

        if x.dim() == 4:
            # ----- 2D path -----
            x2d = self._to_3ch(x)
            cnn_feat, vit_feat = self.backbone(x2d, stop_grad_cnn_to_vit=stop_grad_cnn_to_vit)

            if self.two_steps:
                z_local = self.local_proj(self.pool2vec(cnn_feat))
                z_global = self.global_proj(self.pool2vec(vit_feat))
                return {"z_local": z_local, "z_global": z_global}
            else:
                z_global = self.global_proj(self.pool2vec(vit_feat))
                return {"z_global": z_global}

        elif x.dim() == 5:
            # ----- 3D path (slice-based) -----
            # x: [B, C, D, H, W]
            B, C, D, H, W = x.shape

            # (B*D, C, H, W)
            x2d = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
            x2d = self._to_3ch(x2d)

            # backbone on all slices
            cnn_feat, vit_feat = self.backbone(x2d, stop_grad_cnn_to_vit=stop_grad_cnn_to_vit)

            # slice embeddings: [B*D, E]
            z_local_slice = self.local_proj(self.pool2vec(cnn_feat)) if self.two_steps else None
            z_global_slice = self.global_proj(self.pool2vec(vit_feat))  # 先投影成 slice embedding 再聚合

            # reshape to [B, D, E]
            z_global_slice = z_global_slice.view(B, D, -1)
            z_global = self._agg_slices(z_global_slice)  # [B, E]

            if self.two_steps:
                z_local_slice = z_local_slice.view(B, D, -1)  # [B, D, E]
                z_local = z_local_slice.reshape(B * D, -1)     # [B*D, E]
                return {"z_local": z_local, "z_global": z_global}

            else:
                return {"z_global": z_global}

        else:
            raise ValueError(f"Expected x dim 4 or 5, got {x.dim()}")


    def forward(self, x1, x2=None):
        o1 = self.forward_one(x1)
        if x2 is None:
            return o1

        o2 = self.forward_one(x2)
        return o1, o2

    def forward_feat_one(self, x: torch.Tensor):
        stop_grad_cnn_to_vit = bool(self.two_steps)

        if x.dim() == 4:
            x2d = self._to_3ch(x)
            cnn_feat, vit_feat = self.backbone(x2d,
                stop_grad_cnn_to_vit=stop_grad_cnn_to_vit,
                mask_cnn=self.mask_cnn)
            return {
                "feat_global": self.pool2vec(vit_feat),
                "feat_cnn": self.pool2vec(cnn_feat),
            }

        elif x.dim() == 5:
            B, C, D, H, W = x.shape
            x2d = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
            x2d = self._to_3ch(x2d)

            cnn_feat, vit_feat = self.backbone(x2d,
                stop_grad_cnn_to_vit=stop_grad_cnn_to_vit,
                mask_cnn=self.mask_cnn)

            feat_global_slice = self.pool2vec(vit_feat).view(B, D, -1)
            feat_global = self._agg_slices(feat_global_slice)

            feat_cnn_slice = self.pool2vec(cnn_feat).view(B, D, -1)
            feat_cnn = self._agg_slices(feat_cnn_slice)

            return {"feat_global": feat_global, "feat_cnn": feat_cnn}

        else:
            raise ValueError(f"Expected x dim 4 or 5, got {x.dim()}")


import torch
import torch.nn as nn

class HybridViT3DClassifier(nn.Module):
    def __init__(self, num_classes: int, two_steps: bool = False,
                 slice_agg: str = "mean", probe_level: str = "vit"):
        super().__init__()
        self.probe_level = probe_level
        self.ssl_backbone = CLHybridViT(use_proj=False, two_steps=two_steps, slice_agg=slice_agg)
        if probe_level == "vit":
            self.classifier = nn.Linear(self.ssl_backbone.out_dim, num_classes)
        elif probe_level == "cnn":
            self.classifier = nn.LazyLinear(num_classes)
        else:
            raise ValueError(f"Unknown probe_level: {probe_level}")

    def forward(self, x):
        out = self.ssl_backbone.forward_feat_one(x)
        feat = out["feat_cnn"] if self.probe_level == "cnn" else out["feat_global"]
        logits = self.classifier(feat)
        return logits