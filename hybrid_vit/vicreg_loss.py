import math
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.optim as optim
import torch.nn as nn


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
    
    Args:
        optimizer: the optimizer
        global_step: current optimizer step count (NOT DataLoader step)
        base_lr: peak learning rate (e.g. 0.2 * effective_bs / 256)
        warmup_epochs: number of warmup epochs (typically 10)
        total_epochs: total training epochs
        steps_per_epoch: optimizer steps per epoch 
                         (= DataLoader steps // accum_steps)
    Returns:
        current lr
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
    def __init__(self, in_dim=None, hidden_dim=8192, out_dim=8192, num_layers=3, use_bn=True):
        super().__init__()
        assert num_layers >= 2
        layers = []
        for i in range(num_layers-1):
            if i == 0:
                lin = nn.LazyLinear(hidden_dim, bias=not use_bn) if in_dim is None else nn.Linear(in_dim, hidden_dim, bias=not use_bn)
                layers.append(lin)
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU(inplace=True))

            elif i < num_layers - 2:
                lin = nn.Linear(hidden_dim, hidden_dim, bias=not use_bn)
                layers.append(lin)
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_dim, out_dim, bias=True))
        self.net = nn.Sequential(*layers)
        #     layers.append(nn.Linear(dims[i], dims[i+1], bias=not use_bn))
        #     if i < num_layers-2:
        #         if use_bn: 
        #             layers.append(nn.BatchNorm1d(dims[i+1]))
        #         layers.append(nn.ReLU(inplace=True))
        # self.net = nn.Sequential(*layers)
    def forward(self, x): 
        return self.net(x)


def _gather_if_dist(x):
    if dist.is_available() and dist.is_initialized():
        out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x)
        return torch.cat(out, dim=0)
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
        B, D = x.shape
        # Force fp32 for MSE: bf16 underflows when view differences are tiny
        repr_loss = F.mse_loss(x.float(), y.float())

        x = _gather_if_dist(x)
        y = _gather_if_dist(y)

        std_x = torch.sqrt(x.var(0) + self.eps)
        std_y = torch.sqrt(y.var(0) + self.eps)
        std_loss = (F.relu(1 - std_x).mean() + F.relu(1 - std_y).mean()) / 2

        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        cov_loss = (off_diagonal((x.T @ x)/(B-1)).pow(2).sum()/D +
               off_diagonal((y.T @ y)/(B-1)).pow(2).sum()/D)

        total_loss = self.sim_coeff*repr_loss + self.var_coeff*std_loss + self.cov_coeff*cov_loss

        if return_details:
            return {
                "loss": total_loss,
                "inv": repr_loss.detach(),        # invariance (MSE)
                "var": std_loss.detach(),          # variance regularization
                "cov": cov_loss.detach(),          # covariance regularization
                "std_x": std_x.mean().detach(),    # mean std of x (should be ≥ 1)
                "std_y": std_y.mean().detach(),    # mean std of y (should be ≥ 1)
            }
        return total_loss



#----------------- SimSiam model -----------------
def neg_cosine_similarity(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    # p, z: [B, D]
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p * z).sum(dim=1).mean()

class SimSiamPredictor(nn.Module):
    """2-layer MLP predictor: dim -> hidden -> dim"""
    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim)  # last layer typically no BN
        )

    def forward(self, x):
        return self.net(x)


class SimSiamLoss(nn.Module):
    """
    SimSiam loss: symmetrized negative cosine similarity with stop-gradient.
    loss = 0.5 * (D(p1, sg(z2)) + D(p2, sg(z1)))
    where D = negative cosine similarity, sg = stop gradient
    """
    def forward(self, p1, z1, p2, z2, return_details=False):
        # stop gradient on z (projection output), not on p (predictor output)
        loss1 = neg_cosine_similarity(p1, z2.detach())
        loss2 = neg_cosine_similarity(p2, z1.detach())
        loss = 0.5 * (loss1 + loss2)

        if return_details:
            # cos sim = -loss (since loss = -cos_sim)
            with torch.no_grad():
                cos1 = F.cosine_similarity(p1, z2.detach(), dim=1).mean()
                cos2 = F.cosine_similarity(p2, z1.detach(), dim=1).mean()
                avg_cos = 0.5 * (cos1 + cos2)
                # collapse indicator: std of embeddings across batch
                z_std = F.normalize(z1.float(), dim=1).std(dim=0).mean()
            return {
                "loss": loss,
                "cos_sim": avg_cos,
                "z_std": z_std,        # if → 0, representations collapsed
            }
        return loss


class MomentumEncoder(nn.Module):
    """
    Exponential Moving Average (EMA) copy of an encoder for MoCo.
    All parameters are updated via EMA, no gradient flows through this encoder.
    """
    def __init__(self, base_encoder: nn.Module, m: float = 0.999):
        super().__init__()
        import copy
        self.encoder = copy.deepcopy(base_encoder)
        self.m = m
        # freeze all params
        for p in self.encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, online_encoder: nn.Module):
        """EMA update: θ_m = m * θ_m + (1 - m) * θ_online"""
        for p_m, p_o in zip(self.encoder.parameters(),
                            online_encoder.parameters()):
            p_m.data.mul_(self.m).add_(p_o.data, alpha=1.0 - self.m)

    def forward(self, *args, **kwargs):
        return self.encoder(*args, **kwargs)


class MoCov2Loss(nn.Module):
    """
    MoCo v2 InfoNCE loss with momentum queue.
    Uses a fixed-size queue of negative embeddings.
    """
    def __init__(self, dim: int = 4096, queue_size: int = 4096, temperature: float = 0.2):
        super().__init__()
        self.T = temperature
        self.queue_size = queue_size

        # queue: [dim, queue_size], each column is a normalized embedding
        self.register_buffer("queue", torch.randn(dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """
        keys: [B, D] — momentum encoder outputs (already normalized)
        """
        B = keys.shape[0]
        ptr = int(self.queue_ptr)

        if ptr + B <= self.queue_size:
            self.queue[:, ptr:ptr + B] = keys.T
        else:
            # wrap around
            remain = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:remain].T
            self.queue[:, :B - remain] = keys[remain:].T

        ptr = (ptr + B) % self.queue_size
        self.queue_ptr[0] = ptr

    def forward(self, q, k, return_details=False):
        """
        q: [B, D] — online encoder output (query)
        k: [B, D] — momentum encoder output (key), no grad
        """
        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)

        # positive logits: [B, 1]
        l_pos = torch.einsum("bd,bd->b", q, k).unsqueeze(-1) / self.T

        # negative logits: [B, queue_size]
        l_neg = torch.einsum("bd,dk->bk", q, self.queue.clone().detach()) / self.T

        # logits: [B, 1 + queue_size]
        logits = torch.cat([l_pos, l_neg], dim=1)

        # labels: positives are at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        loss = F.cross_entropy(logits, labels)

        # enqueue current keys
        self._dequeue_and_enqueue(k)

        if return_details:
            with torch.no_grad():
                avg_pos_sim = l_pos.mean().item() * self.T  # undo temperature
                avg_neg_sim = l_neg.mean().item() * self.T
                acc = (logits.argmax(dim=1) == labels).float().mean()
            return {
                "loss": loss,
                "pos_sim": avg_pos_sim,
                "neg_sim": avg_neg_sim,
                "acc": acc,           # retrieval accuracy (should be high)
            }
        return loss