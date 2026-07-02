"""
scripts/train_utils/__init__.py
================================
Convenience re-exports for training utilities.

Usage:
    from train_utils import CleanProgressBar, get_dataset, init_backbone_from_ckpt
    # or
    from train_utils.callbacks import CleanProgressBar
"""

from .callbacks import CleanProgressBar, MemorySummaryCallback, ValCurveCSVCallback
from .data import get_dataset
from .checkpoint import init_backbone_from_ckpt, freeze_for_finetune
from .downstream import (
    DownstreamRunConfig,
    build_downstream_dataset_bundle,
    build_downstream_model,
    parse_triplet,
)
from .lightning import (
    build_callbacks,
    build_trainer,
    build_wandb_logger,
    build_weighted_datamodule,
    monitor_for_benchmark,
)
from .runtime import (
    accelerator_name,
    configure_cuda_runtime,
    is_main_process,
    seed_everything,
    setup_ddp,
)
