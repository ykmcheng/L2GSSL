"""
Reusable downstream training builders.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import get_dataset
from .lightning import build_weighted_datamodule


@dataclass(frozen=True)
class DownstreamRunConfig:
    dataset: str
    model: str
    output_root: Path
    run_name: str
    fold: int
    label_fraction: float
    label_seed: int
    batch_size: int
    workers: int

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.dataset / self.run_name


@dataclass(frozen=True)
class DatasetBundle:
    train: Any
    val: Any
    datamodule: Any


def parse_triplet(value: str):
    return tuple(int(x.strip()) for x in value.split(","))


def build_downstream_dataset_bundle(
    *,
    dataset: str,
    fold: int,
    label_fraction: float,
    label_seed: int,
    batch_size: int,
    workers: int,
    train_kwargs: dict | None = None,
    val_kwargs: dict | None = None,
    seed: int | None = None,
    pin_memory: bool | None = None,
) -> DatasetBundle:
    train_options = {
        "fold": fold,
        "split": "train",
        "flip": True,
        "noise": False,
        "random_center": True,
        "random_rotate": True,
        "fraction": label_fraction,
        "fraction_seed": label_seed,
    }
    if train_kwargs:
        train_options.update(train_kwargs)

    val_options = {"fold": fold, "split": "val"}
    if val_kwargs:
        val_options.update(val_kwargs)

    ds_train = get_dataset(dataset, **train_options)
    ds_val = get_dataset(dataset, **val_options)
    dm = build_weighted_datamodule(
        ds_train=ds_train,
        ds_val=ds_val,
        batch_size=batch_size,
        num_workers=workers,
        seed=label_seed if seed is None else seed,
        pin_memory=pin_memory,
    )
    return DatasetBundle(train=ds_train, val=ds_val, datamodule=dm)


def build_downstream_model(
    model_name: str,
    *,
    pretrained: bool = False,
    diff_lr: bool = True,
    slice_fusion: str = "transformer",
    head_type: str = "linear",
    head_scale: float = 20.0,
    label_smoothing: float = 0.0,
    voco_kwargs: dict | None = None,
):
    if model_name == "ResNet":
        from mst.models.resnet import ResNet

        return ResNet(
            in_ch=1,
            out_ch=2,
            spatial_dims=3,
            pretrained=pretrained,
            loss_kwargs={"label_smoothing": label_smoothing},
        )
    if model_name == "ResNetSliceTrans":
        from mst.models.resnet import ResNetSliceTrans

        return ResNetSliceTrans(
            in_ch=1,
            out_ch=2,
            spatial_dims=2,
            pretrained=pretrained,
            loss_kwargs={"label_smoothing": label_smoothing},
        )
    if model_name == "DinoV2ClassifierSlice":
        from mst.models.dino import DinoV2ClassifierSlice

        return DinoV2ClassifierSlice(
            in_ch=3,
            out_ch=2,
            spatial_dims=2,
            enable_linear=True,
            head_type=head_type,
            head_scale=head_scale,
            use_slice_pos_emb=True,
            pretrained=pretrained,
            diff_lr=diff_lr,
            slice_fusion=slice_fusion,
            loss_kwargs={"label_smoothing": label_smoothing},
        )
    if model_name == "VoCoSwinClassifier":
        from baselines.voco.downstream import VoCoSwinClassifier

        return VoCoSwinClassifier(**(voco_kwargs or {}))
    raise ValueError(f"Unknown model: {model_name}")
