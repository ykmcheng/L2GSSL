"""
Runtime helpers shared by training entrypoints.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pytorch_lightning as pl
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class RuntimeContext:
    is_ddp: bool
    local_rank: int
    rank: int
    world_size: int
    device: torch.device


def setup_ddp(backend: str = "nccl", use_device_id: bool = True) -> RuntimeContext:
    """Initialize torch DDP from environment variables when launched with torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        if use_device_id:
            try:
                dist.init_process_group(backend=backend, device_id=torch.device(f"cuda:{local_rank}"))
            except TypeError:
                dist.init_process_group(backend=backend)
        else:
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        return RuntimeContext(True, local_rank, rank, world_size, device)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return RuntimeContext(False, 0, 0, 1, device)


def is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def seed_everything(seed: int) -> None:
    pl.seed_everything(seed, workers=True)


def configure_cuda_runtime(
    *,
    cuda_alloc_conf: str | None = None,
    matmul_precision: str = "high",
    h100_safe_math: bool = False,
) -> None:
    if cuda_alloc_conf:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = cuda_alloc_conf
    torch.set_float32_matmul_precision(matmul_precision)
    if h100_safe_math and torch.cuda.is_available() and "H100" in torch.cuda.get_device_name():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def accelerator_name() -> str:
    return "gpu" if torch.cuda.is_available() else "cpu"
