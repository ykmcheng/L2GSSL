import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from models.dino import DinoV2ClassifierSlice


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

def exclude_bias_and_norm(p):
    return p.ndim == 1

def adjust_learning_rate(config, optimizer, loader, step):
    max_steps = config.vicreg_config['epochs'] * len(loader)
    warmup_steps = 10 * len(loader)
    base_lr = 0.2 * config.vicreg_config['batch_size'] / 256
    if step < warmup_steps:
        lr = base_lr * step / warmup_steps
    else:
        step -= warmup_steps
        max_steps -= warmup_steps
        q = 0.5 * (1 + math.cos(math.pi * step / max_steps))
        end_lr = base_lr * 0.001
        lr = base_lr * q + end_lr * (1 - q)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr

class Projector(nn.Module):
    def __init__(self, in_dim, hidden_dim=8192, out_dim=8192, num_layers=3, use_bn=True):
        super().__init__()
        assert num_layers >= 2
        dims = [in_dim] + [hidden_dim]*(num_layers-2) + [out_dim]
        layers = []
        for i in range(num_layers-1):
            layers.append(nn.Linear(dims[i], dims[i+1], bias=not use_bn))
            if i < num_layers-2:
                if use_bn: 
                    layers.append(nn.BatchNorm1d(dims[i+1]))
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


class FullGatherLayer(torch.autograd.Function):
    """
    Gather tensors from all process and support backward propagation
    for the gradients across processes.
    """

    @staticmethod
    def forward(ctx, x):
        output = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)
        dist.all_reduce(all_gradients)
        return all_gradients[dist.get_rank()]


class LARS(optim.Optimizer):
    def __init__(
        self,
        params,
        lr,
        weight_decay=0,
        momentum=0.9,
        eta=0.001,
        weight_decay_filter=None,
        lars_adaptation_filter=None,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            eta=eta,
            weight_decay_filter=weight_decay_filter,
            lars_adaptation_filter=lars_adaptation_filter,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                dp = p.grad

                if dp is None:
                    continue

                if g["weight_decay_filter"] is None or not g["weight_decay_filter"](p):
                    dp = dp.add(p, alpha=g["weight_decay"])

                if g["lars_adaptation_filter"] is None or not g[
                    "lars_adaptation_filter"
                ](p):
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(
                        param_norm > 0.0,
                        torch.where(
                            update_norm > 0, (g["eta"] * param_norm / update_norm), one
                        ),
                        one,
                    )
                    dp = dp.mul(q)

                param_state = self.state[p]
                if "mu" not in param_state:
                    param_state["mu"] = torch.zeros_like(p)
                mu = param_state["mu"]
                mu.mul_(g["momentum"]).add_(dp)

                p.add_(mu, alpha=-g["lr"])


class VICRegLoss(nn.Module):
    def __init__(self, sim_coeff=25.0, var_coeff=25.0, cov_coeff=1.0, eps=1e-4):
        super().__init__()
        self.sim_coeff, self.var_coeff, self.cov_coeff, self.eps = sim_coeff, var_coeff, cov_coeff, eps
    def forward(self, x, y):
        B, D = x.shape
        repr_loss = F.mse_loss(x, y)

        x = torch.cat(FullGatherLayer.apply(x), dim=0)
        y = torch.cat(FullGatherLayer.apply(y), dim=0)

        std_x = torch.sqrt(x.var(0) + self.eps)
        std_y = torch.sqrt(y.var(0) + self.eps)
        std_loss = (F.relu(1 - std_x).mean() + F.relu(1 - std_y).mean()) / 2

        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        cov_loss = (off_diagonal((x.T @ x)/(B-1)).pow(2).sum()/D +
               off_diagonal((y.T @ y)/(B-1)).pow(2).sum()/D)

        return self.sim_coeff*repr_loss + self.var_coeff*std_loss + self.cov_coeff*cov_loss


class DinoV2VICRegPretrainer(BasicClassifier):
    
    def __init__(
        self,
        in_ch,
        spatial_dims = 2,
        pretrained = True,
        model_size = 's', # [s, b, l, 'g']
        use_registers = False,
        use_bottleneck = False,
        use_slice_pos_emb = False,
        slice_fusion = 'transformer',
        rotary_positional_encoding = None,
        freeze = False,
        # projector 超參
        projector_hidden_dim = 8192,
        projector_out_dim = 8192,
        projector_layers = 3,
        projector_use_bn = True,
        # 損失係數
        vicreg_sim = 25.0,
        vicreg_var = 25.0,
        vicreg_cov = 1.0,
        local_loss_coeff = 1.0,         # 新增：切片層權重
        global_loss_coeff = 1.0,        # CLS 層權重
        consistency = False,            # 是否使用一致性損失
        consistency_coeff = 0.5,        # 新增：mean(slice) ↔ CLS 一致性
        optimizer_kwargs={'lr': 1e-6, 'weight_decay': 1e-2},
        **kwargs
    ):
        super().__init__(in_ch, out_ch=0, spatial_dims=spatial_dims, optimizer_kwargs=optimizer_kwargs, **kwargs)

        # 共享骨幹（分類 linear 關閉）
        self.backbone = DinoV2ClassifierSlice(
            in_ch=in_ch, out_ch=0, spatial_dims=spatial_dims, pretrained=pretrained,
            save_attn=False, rotary_positional_encoding=rotary_positional_encoding,
            optimizer_kwargs=optimizer_kwargs, model_size=model_size, use_registers=use_registers,
            use_bottleneck=use_bottleneck, use_slice_pos_emb=use_slice_pos_emb,
            enable_linear=False, enable_trans=True, slice_fusion=slice_fusion, freeze=freeze_backbone,
        )

        self.emb_dim = self.backbone.emb_ch
        # Global/Local projector 分開（也可以共用；這裡默認分開較穩定）
        self.global_projector = Projector(self.emb_dim, projector_hidden_dim, projector_out_dim,
                                             projector_layers, projector_use_bn)
        self.slice_projector  = Projector(self.emb_dim, projector_hidden_dim, projector_out_dim,
                                             projector_layers, projector_use_bn)

        self.vicreg = VICRegLoss(sim_coeff=vicreg_sim, var_coeff=vicreg_var, cov_coeff=vicreg_cov)
        self.local_loss_coeff = float(local_loss_coeff)
        self.global_loss_coeff = float(global_loss_coeff)
        self.consistency_coeff = float(consistency_coeff)

        self.to(self.device)

    # --------- helpers ---------
    def encode_slices_pretransformer(self, x):
        """
        回傳在 Transformer 之前的切片嵌入（可含 bottleneck 與 slice pos emb）：
          x: [B, 1, D, H, W] -> h_slices: [B, D, E]
        """
        B, C, D, H, W = x.shape
        x = rearrange(x, 'b c d h w -> (b d c) h w')      # [(B*D), 1, H, W]
        x = x[:, None].repeat(1, 3, 1, 1)                 # 灰階轉 RGB
        h = self.backbone.encoder(x)                      # [(B*D), E]
        if hasattr(self.backbone, 'bottleneck'):
            h = self.backbone.bottleneck(h)
        h = rearrange(h, '(b d) e -> b d e', b=B)         # [B, D, E]

        # 這裡是在「DINO 與 Transformer 之間」加 loss，所以（可選）加 slice 位置編碼
        if hasattr(self.backbone, 'slice_pos_emb'):
            pos = torch.arange(0, h.shape[1], dtype=torch.long, device=h.device)
            h = h + self.backbone.slice_pos_emb(pos)      # broadcasting: [D,E] + [B,D,E]

        return h

    def apply_slice_fusion_cls(self, h_slices, src_key_padding_mask):
        """
        使用與 backbone 相同的 slice-fusion，把 h_slices 轉成 CLS 向量。
          h_slices: [B, D, E] -> h_cls: [B, E]
        """
        assert self.backbone.slice_fusion_type == 'transformer', "只在 transformer slice_fusion 支援此路徑"
        B, D, E = h_slices.shape
        x = torch.cat([self.backbone.cls_token.repeat(B, 1, 1), h_slices], dim=1)  # [B, 1+D, E]

        if src_key_padding_mask is not None:
            src_key_padding_mask = src_key_padding_mask.to(x.device)               # [B, D] True=padding
            cls_pad = torch.zeros((B, 1), device=x.device, dtype=torch.bool)
            pad_mask = torch.cat([cls_pad, src_key_padding_mask], dim=1)           # [B, 1+D]
        else:
            pad_mask = None

        x = self.backbone.slice_fusion(x, src_key_padding_mask=pad_mask)           # [B, 1+D, E]
        return x[:, 0]                                                              # CLS [B, E]

    @staticmethod
    def _masked_flatten(z, pad_mask):
        """
        z: [B, D, P]; pad_mask: [B, D] (True=padding)
        -> [N_valid, P]
        """
        if pad_mask is None:
            return z.reshape(-1, z.shape[-1])
        valid = ~pad_mask
        return z[valid]

    @staticmethod
    def _masked_mean(z, pad_mask):
        """
        z: [B, D, P]; pad_mask: [B, D] (True=padding)
        -> [B, P]
        """
        if pad_mask is None:
            return z.mean(dim=1, keepdim=False)
        valid = ~pad_mask                                                           # [B, D]
        sums = (z * valid[..., None]).sum(dim=1)                                    # [B, P]
        counts = valid.sum(dim=1).clamp(min=1).unsqueeze(-1)                        # [B, 1]
        return sums / counts

    @torch.no_grad()
    def encode(self, x, src_key_padding_mask=None):
        """給 linear probe / 下游用：回傳 CLS embedding（不經 projector）。"""
        self.backbone.eval()
        h_slices = self.encode_slices_pretransformer(x.to(self.device))
        h_cls = self.apply_slice_fusion_cls(h_slices, src_key_padding_mask)
        return h_cls

    # --------- training forward ---------
    def forward(
        self,
        view1, view2,                                    # [B, 1, D, H, W]
        src_key_padding_mask1=None, src_key_padding_mask2=None,
        return_parts = False
    ):
        # ----- Local：每張切片 -----
        h1_s = self.encode_slices_pretransformer(view1.to(self.device))           # [B, D, E]
        h2_s = self.encode_slices_pretransformer(view2.to(self.device))           # [B, D, E]

        # projector 需吃 2D，所以攤平成 [N_valid, E]
        z1_s = self.slice_projector(self._masked_flatten(h1_s, src_key_padding_mask1))  # [N, P]
        z2_s = self.slice_projector(self._masked_flatten(h2_s, src_key_padding_mask2))  # [N, P]
        local_loss = self.vicreg(z1_s, z2_s)

        # ----- Global：經 Transformer 的 CLS -----
        h1_g = self.apply_slice_fusion_cls(h1_s, src_key_padding_mask1)           # [B, E]
        h2_g = self.apply_slice_fusion_cls(h2_s, src_key_padding_mask2)           # [B, E]
        z1_g = self.global_projector(h1_g)                                         # [B, P]
        z2_g = self.global_projector(h2_g)                                         # [B, P]
        global_loss = self.vicreg(z1_g, z2_g)

        # ----- Consistency（可選）：mean(slice z) 對齊 global z -----
        if consistency:
            mean_z1 = self._masked_mean(rearrange(self.slice_projector(h1_s.reshape(-1, h1_s.shape[-1])),
                                                  '(b d) p -> b d p', b=h1_s.shape[0]),
                                         src_key_padding_mask1)                         # [B, P]
            mean_z2 = self._masked_mean(rearrange(self.slice_projector(h2_s.reshape(-1, h2_s.shape[-1])),
                                                  '(b d) p -> b d p', b=h2_s.shape[0]),
                                     src_key_padding_mask2)                         # [B, P]
            consistence_loss = 0.5*(F.mse_loss(mean_z1, z1_g) + F.mse_loss(mean_z2, z2_g))
        else:
            consistence_loss = 0
            
        # 總損失
        loss = (self.local_loss_coeff * local_loss +
                self.global_loss_coeff * global_loss +
                self.consistency_coeff * consistence_loss)

        if return_parts:
            return {
                "loss": loss,
                "local_vicreg": local_loss,
                "global_vicreg": global_loss,
                "consistency": consistence_loss,
                "z1_slices": z1_s, "z2_slices": z2_s,
                "z1_global": z1_g, "z2_global": z2_g
            }
        return loss