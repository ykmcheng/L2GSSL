"""
PyTorch Lightning construction helpers for downstream training scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from pytorch_lightning.callbacks import DeviceStatsMonitor, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.trainer import Trainer

from data.datamodules import DataModule

from .callbacks import CleanProgressBar, MemorySummaryCallback, ValCurveCSVCallback
from .runtime import accelerator_name


@dataclass(frozen=True)
class MonitorConfig:
    metric: str
    mode: str


def monitor_for_benchmark(benchmark: str) -> MonitorConfig:
    if benchmark == "AP":
        return MonitorConfig("val/AP_macro", "max")
    if benchmark == "AUC_ROC":
        return MonitorConfig("val/AUC_ROC", "max")
    if benchmark == "Val_Loss":
        return MonitorConfig("val/loss", "min")
    raise ValueError(f"Unknown benchmark: {benchmark}")


def class_weights_from_dataset(ds_train):
    class_counts = ds_train.df[ds_train.LABEL].value_counts()
    class_weights = 0.5 / class_counts
    return ds_train.df[ds_train.LABEL].map(lambda x: class_weights[x]).values


def build_weighted_datamodule(
    *,
    ds_train,
    ds_val,
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool | None = None,
):
    return DataModule(
        ds_train=ds_train,
        ds_val=ds_val,
        ds_test=ds_val,
        batch_size=batch_size,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        weights=class_weights_from_dataset(ds_train),
        num_workers=num_workers,
        seed=seed,
    )


def build_callbacks(
    *,
    run_dir: Path,
    monitor: MonitorConfig,
    patience: int,
    min_delta: float,
    no_early_stopping: bool,
    val_curve_name: str = "val_curve.csv",
):
    lr_monitor = LearningRateMonitor(logging_interval="step")
    checkpointing = ModelCheckpoint(
        dirpath=str(run_dir),
        monitor=monitor.metric,
        save_last=True,
        save_top_k=1,
        mode=monitor.mode,
        filename="{epoch:02d}-best",
    )
    callbacks = [
        checkpointing,
        lr_monitor,
        DeviceStatsMonitor(),
        MemorySummaryCallback(),
        CleanProgressBar(),
        ValCurveCSVCallback(csv_path=run_dir / val_curve_name),
    ]
    if not no_early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor=monitor.metric,
                min_delta=min_delta,
                patience=patience,
                mode=monitor.mode,
                verbose=True,
            )
        )
    return callbacks, checkpointing


def build_wandb_logger(project: str, name: str):
    return WandbLogger(project=project, name=name, log_model=False)


def build_trainer(
    *,
    run_dir: Path,
    callbacks,
    logger,
    accum_steps: int,
    epochs: int,
    log_every_n_steps: int,
    val_batches: int,
    precision: str | None = None,
):
    return Trainer(
        accelerator=accelerator_name(),
        accumulate_grad_batches=accum_steps,
        precision=precision or ("16-mixed" if torch.cuda.is_available() else "32"),
        default_root_dir=str(run_dir),
        callbacks=callbacks,
        enable_checkpointing=True,
        check_val_every_n_epoch=1,
        log_every_n_steps=log_every_n_steps,
        limit_val_batches=val_batches,
        max_epochs=epochs,
        num_sanity_val_steps=2,
        logger=logger,
    )
