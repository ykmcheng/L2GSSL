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



def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

def exclude_bias_and_norm(p):
    return p.ndim == 1

def adjust_learning_rate(optimizer, global_step, base_lr,
                         warmup_epochs, total_epochs, steps_per_epoch):
    """
    Linear warmup + cosine annealing scheduler (VICReg paper standard).
    """
    max_steps = total_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    if global_step < warmup_steps:
        # linear warmup: 0 → base_lr
        lr = base_lr * global_step / max(warmup_steps, 1)
    else:
        # cosine annealing: base_lr → end_lr
        progress = global_step - warmup_steps
        remaining = max_steps - warmup_steps
        q = 0.5 * (1 + math.cos(math.pi * progress / max(remaining, 1)))
        end_lr = base_lr * 0.001
        lr = base_lr * q + end_lr * (1 - q)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr

class Projector(nn.Module):
    def __init__(self, in_dim, hidden_dim=8192, out_dim=8192, num_layers=3, norm="bn", bn_on_last_layer=False):
        super().__init__()
        assert num_layers >= 2
        dims = [in_dim] + [hidden_dim]*(num_layers-2) + [out_dim]
        layers = []
        for i in range(num_layers-1):
            is_last_layer = (i == num_layers - 2)
            will_use_norm = (not is_last_layer) or (is_last_layer and bn_on_last_layer)
            # 如果下一層要接 BN，這層 Linear 就不要 bias
            use_bias = not (will_use_norm and norm == "bn")
            layers.append(nn.Linear(dims[i], dims[i+1], bias=use_bias))
            
            if not is_last_layer:
                if norm == "bn":
                    layers.append(nn.BatchNorm1d(dims[i+1]))
                elif norm == "ln":
                    layers.append(nn.LayerNorm(dims[i+1]))
                layers.append(nn.ReLU(inplace=False))
            else:
                if bn_on_last_layer:
                    if norm == "bn":
                        layers.append(nn.BatchNorm1d(dims[i+1], affine=False))
                    elif norm == "ln":
                        layers.append(nn.LayerNorm(dims[i+1], elementwise_affine=False))
                
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)




class GatherLayer(torch.autograd.Function):
    """
    正確處理跨卡梯度的 Gather Layer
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
        # 把屬於這張卡的梯度精準派發回去
        return all_gradients[dist.get_rank()]

def gather_with_grad(x):
    """
    取代原本 _gather_if_dist 的安全函數
    """
    if dist.is_available() and dist.is_initialized():
        # 1. 透過帶有 Autograd 的 Layer 收集 (回傳 Tuple)
        out_tuple = GatherLayer.apply(x)
        # 2. 拼接成單一 Tensor
        return torch.cat(out_tuple, dim=0)
    return x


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
    def forward(self, x, y, return_details=False):
        # 1. 強制提升到 FP32，確保計算過程無精度流失
        x = x.float()
        y = y.float()
        
        repr_loss = F.mse_loss(x, y)

        # 2. 收集全局特徵
        x = gather_with_grad(x)
        y = gather_with_grad(y)
        
        # 3. 取得「收集後」的真實 Batch Size，修復分母 Bug
        B_total, D = x.shape
        denom = max(B_total - 1, 1) # 避免 batch_size=1 時除以 0

        std_x = torch.sqrt(x.var(0) + self.eps)
        std_y = torch.sqrt(y.var(0) + self.eps)
        std_loss = (F.relu(1 - std_x).mean() + F.relu(1 - std_y).mean()) / 2

        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        
        # 使用修正後的分母
        cov_x = (x.T @ x) / denom
        cov_y = (y.T @ y) / denom
        
        cov_loss = (off_diagonal(cov_x).pow(2).sum() / D +
                    off_diagonal(cov_y).pow(2).sum() / D)

        total_loss = self.sim_coeff*repr_loss + self.var_coeff*std_loss + self.cov_coeff*cov_loss

        if return_details:
            return {
                "loss": total_loss,
                "inv": repr_loss.detach(),
                "var": std_loss.detach(),
                "cov": cov_loss.detach(),
            }
        return total_loss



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
        # two_steps settings
        two_steps = True,
        # projector 超參
        projector_hidden_dim = 2048,
        projector_out_dim = 2048,
        projector_layers = 3,
        norm = "ln",
        projector_bn_on_last = False,
        # 損失係數
        vicreg_sim = 25.0,
        vicreg_var = 25.0,
        vicreg_cov = 1.0,
        local_loss_coeff = 1.0,         # 新增：切片層權重
        global_loss_coeff = 1.0,        # CLS 層權重
        detach_global = True,
        consistency = True,            # 是否使用一致性損失
        consistency_coeff = 0.5,        # 新增：mean(slice) ↔ CLS 一致性
        optimizer_kwargs={'lr': 1e-6, 'weight_decay': 1e-2},
        **kwargs
    ):
        drop_path_rate = kwargs.pop("drop_path_rate", 0.0)
        super().__init__(in_ch, out_ch=0, spatial_dims=spatial_dims, optimizer_kwargs=optimizer_kwargs, **kwargs)

        # 共享骨幹（分類 linear 關閉）
        self.backbone = DinoV2ClassifierSlice(
            in_ch=in_ch, out_ch=0, spatial_dims=spatial_dims, pretrained=pretrained,
            save_attn=False, rotary_positional_encoding=rotary_positional_encoding,
            optimizer_kwargs=optimizer_kwargs, model_size=model_size, use_registers=use_registers,
            use_bottleneck=use_bottleneck, use_slice_pos_emb=use_slice_pos_emb,
            enable_linear=False, enable_trans=True, slice_fusion=slice_fusion, freeze=freeze,
            drop_path_rate=drop_path_rate,
        )

        self.emb_dim = self.backbone.emb_ch
        # Global/Local projector 分開（也可以共用；這裡默認分開較穩定）
        self.global_projector = Projector(self.emb_dim, projector_hidden_dim, projector_out_dim,
                                             projector_layers, norm, projector_bn_on_last)
        if two_steps:
            self.slice_projector  = Projector(self.emb_dim, projector_hidden_dim, projector_out_dim,
                                                 projector_layers, norm, projector_bn_on_last)
        else:
            self.slice_projector  = nn.Identity()

        self.vicreg = VICRegLoss(sim_coeff=vicreg_sim, var_coeff=vicreg_var, cov_coeff=vicreg_cov)
        self.consistency = consistency if two_steps else False
        self.local_loss_coeff = float(local_loss_coeff)
        self.global_loss_coeff = float(global_loss_coeff)
        self.detach_global = bool(detach_global)
        self.consistency_coeff = float(consistency_coeff)
        self.two_steps = two_steps

        self.to(self.device)

    def encode_slices_range_pretransformer(self, x, z0: int, z1: int):

        B, C, D, H, W = x.shape
        xs = x[:, :, z0:z1]                              # [B, 1, dz, H, W]
        dz = xs.shape[2]

        xs = rearrange(xs, 'b c d h w -> (b d c) h w')   # [(B*dz), H, W]
        xs = xs[:, None].repeat(1, 3, 1, 1)              # grayscale -> RGB
        h = self.backbone.encoder(xs)                    # [(B*dz), E]
        if hasattr(self.backbone, 'bottleneck'):
            h = self.backbone.bottleneck(h)
        h = rearrange(h, '(b d) e -> b d e', b=B)        # [B, dz, E]

        # slice pos emb：要用「原本的絕對 slice index」
        if hasattr(self.backbone, 'slice_pos_emb'):
            pos = torch.arange(z0, z1, device=h.device, dtype=torch.long)  # [dz]
            h = h + self.backbone.slice_pos_emb(pos)                       # broadcast to [B,dz,E]
        return h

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
        if self.two_steps:
            z1_s = self.slice_projector(self._masked_flatten(h1_s, src_key_padding_mask1))  # [N, P]
            z2_s = self.slice_projector(self._masked_flatten(h2_s, src_key_padding_mask2))  # [N, P]
            local_loss = self.vicreg(z1_s, z2_s)
        # ----- Global：經 Transformer 的 CLS -----
            h1_global = h1_s.detach() if self.detach_global else h1_s
            h2_global = h2_s.detach() if self.detach_global else h2_s
            h1_g = self.apply_slice_fusion_cls(h1_global, src_key_padding_mask1)           # [B, E]
            h2_g = self.apply_slice_fusion_cls(h2_global, src_key_padding_mask2)           # [B, E]
            z1_g = self.global_projector(h1_g)                                         # [B, P]
            z2_g = self.global_projector(h2_g)                                         # [B, P]
            global_loss = self.vicreg(z1_g, z2_g)
        else:
            h1_g = self.apply_slice_fusion_cls(h1_s, src_key_padding_mask1)           # [B, E]
            h2_g = self.apply_slice_fusion_cls(h2_s, src_key_padding_mask2)           # [B, E]
            z1_g = self.global_projector(h1_g)                                         # [B, P]
            z2_g = self.global_projector(h2_g)                                         # [B, P]
            global_loss = self.vicreg(z1_g, z2_g)

        # ----- Consistency（可選）：mean(slice z) 對齊 global z -----
        if self.consistency:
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
        if self.two_steps:
            loss = (self.local_loss_coeff * local_loss +
                self.global_loss_coeff * global_loss +
                self.consistency_coeff * consistence_loss)
        else:
            loss = self.global_loss_coeff * global_loss

        if return_parts:
            if self.two_steps:
                return {
                    "loss": loss,
                    "local_vicreg": local_loss,
                    "global_vicreg": global_loss,
                    "consistency": consistence_loss,
                    "z1_slices": z1_s, "z2_slices": z2_s,
                    "z1_global": z1_g, "z2_global": z2_g
                }
            else:
                return {
                    "loss": loss,
                    "z1_global": z1_g, "z2_global": z2_g
                }
        return loss

    def forward_one(self, view1, src_key_padding_mask1=None):
        """
        Forward a single view to extract z_local and z_global.
        Used for 3-phase training with accumulating and explicit loss.
        """
        out = {}
        # Local features
        h1_s = self.encode_slices_pretransformer(view1.to(self.device))
        if self.two_steps:
            out["z_local"] = self.slice_projector(self._masked_flatten(h1_s, src_key_padding_mask1))
            
        # Global features
        h1_global = h1_s.detach() if (self.two_steps and self.detach_global) else h1_s
        h1_g = self.apply_slice_fusion_cls(h1_global, src_key_padding_mask1)
        out["z_global"] = self.global_projector(h1_g)
        
        return out


def train_one_ct_step(model, vicreg_loss_fn, batch, optimizer, device="cuda"):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    view1 = batch["view1"].to(device, non_blocking=True)
    view2 = batch["view2"].to(device, non_blocking=True)
    pad1 = batch.get("pad1", None)
    pad2 = batch.get("pad2", None)

    if pad1 is not None: pad1 = pad1.to(device, non_blocking=True)
    if pad2 is not None: pad2 = pad2.to(device, non_blocking=True)

    K = 4 # K is hardcoded to 4 in the original logic, so keeping it.
    B, _, D, H, W = view1.shape
    chunk = (D + K - 1) // K  # 防止不能整除

    h1_buf, h2_buf = [], []
    local_loss_meter = 0.0
    # ---- (A) Local: 4 次 micro-batch，梯度累積（encoder 只吃 64 slices）----
    for i in range(K):
        z0 = i * chunk
        z1 = min((i + 1) * chunk, D)
        if z1 <= z0:
            continue

        pad1_c = pad1[:, z0:z1] if pad1 is not None else None
        pad2_c = pad2[:, z0:z1] if pad2 is not None else None

        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=(torch.device(device).type=="cuda")):
            h1 = model.encode_slices_range_pretransformer(view1, z0, z1)  # [B,dz,E]
            h2 = model.encode_slices_range_pretransformer(view2, z0, z1)

            z1_s = model.slice_projector(model._masked_flatten(h1, pad1_c))  # [N,P]
            z2_s = model.slice_projector(model._masked_flatten(h2, pad2_c))  # [N,P]

            local_loss = vicreg_loss_fn(z1_s, z2_s) # Use the passed vicreg_loss_fn
            loss_local = model.local_loss_coeff * local_loss

        loss_local.backward()

        # 存給 global 用（global 在 two_steps 下本來就 detach）
        h1_buf.append(h1.detach())
        h2_buf.append(h2.detach())

        del h1, h2, z1_s, z2_s, local_loss, loss_local

    # ---- (B) Global: 等 4 批都算完後才做 forward + backward ----
    h1_full = torch.cat(h1_buf, dim=1)  # [B,D,E]
    h2_full = torch.cat(h2_buf, dim=1)

    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=(torch.device(device).type=="cuda")):
        h1_g = model.apply_slice_fusion_cls(h1_full, pad1)  # [B,E]
        h2_g = model.apply_slice_fusion_cls(h2_full, pad2)

        z1_g = model.global_projector(h1_g)                 # [B,P]
        z2_g = model.global_projector(h2_g)

        global_loss = model.vicreg(z1_g, z2_g)
        loss_global = model.global_loss_coeff * global_loss

    loss_global.backward()

    # ---- (C) consistency：你目前這段會重新跑 slice_projector(全部 slices) 很吃 ----
    # 先給你「保守建議」：如果你目標是先跑通 + 省顯存，先把 consistency 關掉。
    # 若你一定要 consistency，我下面再給你「chunk 版 consistency」寫法。

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return {
    "global_vicreg": float(loss_global.detach().cpu()),
    "local_vicreg": float(local_loss_meter)
    }