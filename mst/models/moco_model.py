import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


class MomentumEncoder(nn.Module):
    """
    Exponential Moving Average (EMA) copy of an encoder for MoCo.
    All parameters are updated via EMA, no gradient flows through this encoder.
    """
    def __init__(self, base_encoder: nn.Module, m: float = 0.999):
        super().__init__()
        self.encoder = copy.deepcopy(base_encoder)
        self.m = m
        for p in self.encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, online_encoder: nn.Module):
        """EMA update: θ_m = m * θ_m + (1 - m) * θ_online"""
        for p_m, p_o in zip(self.encoder.parameters(), online_encoder.parameters()):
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
        self.register_buffer("queue", torch.randn(dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
    
    @torch.no_grad()
    def _concat_all_gather(self, tensor):
        """
        Performs all_gather operation on the provided tensors.
        *** Warning ***: torch.distributed.all_gather has no gradient.
        """
        if not dist.is_available() or not dist.is_initialized():
            return tensor
            
        tensors_gather = [torch.ones_like(tensor)
            for _ in range(dist.get_world_size())]
        dist.all_gather(tensors_gather, tensor, async_op=False)

        output = torch.cat(tensors_gather, dim=0)
        return output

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
        
        # Gather keys from all GPUs for synchronized queue update
        keys_all = self._concat_all_gather(k)
        self._dequeue_and_enqueue(keys_all)

        if return_details:
            with torch.no_grad():
                avg_pos_sim = l_pos.mean().item() * self.T
                avg_neg_sim = l_neg.mean().item() * self.T
                acc = (logits.argmax(dim=1) == labels).float().mean()
            return {"loss": loss, "pos_sim": avg_pos_sim, "neg_sim": avg_neg_sim, "acc": acc}
        return loss
