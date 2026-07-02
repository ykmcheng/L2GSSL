"""LIDC nodule-crop dataset for VoCo-inspired pretraining.

This baseline is intentionally input-matched to the MST/L2GSSL LIDC pipeline:
each sample is a preprocessed LIDC nodule crop rather than a full raw CT series.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data

from data.datasets.dataset_3d_lidc import LIDC_Dataset3D


def _parse_triplet(value, cast=float):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return tuple(cast(v) for v in value)
    return tuple(cast(v.strip()) for v in str(value).split(","))


def _resize_volume(volume: torch.Tensor, spatial_size: Sequence[int]) -> torch.Tensor:
    """Resize [1, X, Y, Z] to [1, *spatial_size]."""
    x = volume.unsqueeze(0)
    x = F.interpolate(x, size=tuple(spatial_size), mode="trilinear", align_corners=True)
    return x.squeeze(0).contiguous()


def _random_flip_rotate_shift(x: torch.Tensor, aug: bool) -> torch.Tensor:
    if not aug:
        return x
    if random.random() < 0.2:
        x = torch.flip(x, dims=(1,))
    if random.random() < 0.2:
        x = torch.flip(x, dims=(2,))
    if random.random() < 0.1:
        x = x + (random.random() * 0.2 - 0.1)
    return x.clamp(-1.0, 1.0).contiguous()


def _crop_3d(volume: torch.Tensor, start: Sequence[int], size: Sequence[int]) -> torch.Tensor:
    sx, sy, sz = [int(v) for v in start]
    dx, dy, dz = [int(v) for v in size]
    return volume[:, sx:sx + dx, sy:sy + dy, sz:sz + dz]


def _to_cx_y_z(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize LIDC tensor output to [C, X, Y, Z]."""
    if hasattr(tensor, "data"):
        tensor = tensor.data
    if tensor.dim() == 5 and tensor.size(0) == 1:
        tensor = tensor[0]
    if tensor.dim() != 4:
        raise ValueError(f"Expected a 4D image tensor, got shape {tuple(tensor.shape)}")
    return tensor.float().contiguous()


def get_position_label_2d(
    crop_size: Sequence[int] = (56, 56, 32),
    nodule_size: Sequence[int] = (224, 224, 32),
    grid_size: int = 4,
):
    """Sample an XY sub-crop and label overlap with a 4x4x1 base grid."""
    crop_x, crop_y, _ = [int(v) for v in crop_size]
    size_x, size_y, _ = [int(v) for v in nodule_size]
    half_x = crop_x // 2
    half_y = crop_y // 2
    center_x = np.random.randint(low=half_x, high=size_x - half_x + 1)
    center_y = np.random.randint(low=half_y, high=size_y - half_y + 1)
    x_min, x_max = center_x - half_x, center_x - half_x + crop_x
    y_min, y_max = center_y - half_y, center_y - half_y + crop_y
    cell_x = size_x // grid_size
    cell_y = size_y // grid_size
    total_area = crop_x * crop_y
    labels = []
    for i in range(grid_size):
        for j in range(grid_size):
            base_x_min, base_x_max = i * cell_x, (i + 1) * cell_x
            base_y_min, base_y_max = j * cell_y, (j + 1) * cell_y
            dx = min(base_x_max, x_max) - max(base_x_min, x_min)
            dy = min(base_y_max, y_max) - max(base_y_min, y_min)
            overlap = 0.0 if dx <= 0 or dy <= 0 else (dx * dy) / total_area
            labels.append(overlap)
    return x_min, y_min, np.asarray(labels, dtype=np.float32)


class LIDCOriginalVoCoDataset(data.Dataset):
    """VoCo-inspired nodule-crop dataset for input-matched L2G comparison."""

    def __init__(
        self,
        data_root: str | Path,
        fold: int = 0,
        split_csv: str | Path | None = None,
        limit_series: int | None = None,
        nodule_size: Sequence[int] = (224, 224, 32),
        crop_size: Sequence[int] = (56, 56, 32),
        model_crop_size: Sequence[int] = (64, 64, 64),
        sw_batch_size: int = 2,
        grid_size: int = 4,
        aug: bool = True,
    ):
        self.data_root = Path(data_root)
        self.fold = fold
        self.nodule_size = tuple(int(v) for v in nodule_size)
        self.crop_size = tuple(int(v) for v in crop_size)
        self.model_crop_size = tuple(int(v) for v in model_crop_size)
        self.sw_batch_size = int(sw_batch_size)
        self.grid_size = int(grid_size)
        self.num_base_crops = self.grid_size * self.grid_size
        self.aug = aug

        if self.nodule_size[0] % self.grid_size != 0 or self.nodule_size[1] % self.grid_size != 0:
            raise ValueError(f"nodule_size XY must be divisible by grid_size: {self.nodule_size}, {self.grid_size}")
        expected_crop = (
            self.nodule_size[0] // self.grid_size,
            self.nodule_size[1] // self.grid_size,
            self.nodule_size[2],
        )
        if tuple(self.crop_size) != expected_crop:
            raise ValueError(f"crop_size must be {expected_crop} for a {self.grid_size}x{self.grid_size}x1 grid")

        self.base = LIDC_Dataset3D(
            path_root=self.data_root,
            fold=fold,
            split="pretrain",
            transform=None,
            image_resize=None,
            resample=None,
            image_crop=self.nodule_size,
            random_center=False,
            to_tensor=False,
            split_csv=split_csv,
        )
        if limit_series is not None:
            self.indices = list(range(min(int(limit_series), len(self.base))))
        else:
            self.indices = list(range(len(self.base)))
        if not self.indices:
            raise RuntimeError(f"No LIDC nodule crops found for fold={fold}, split=pretrain under {self.data_root}")
        print(
            f"[VoCoNoduleDataset] fold={fold} pretrain nodule crops={len(self.indices)} "
            f"nodule_size={self.nodule_size} grid={self.grid_size}x{self.grid_size}x1 "
            f"crop={self.crop_size}->{self.model_crop_size}"
        )

    def __len__(self):
        return len(self.indices)

    def _base_crops(self, volume: torch.Tensor) -> torch.Tensor:
        crops = []
        cell_x, cell_y, _ = self.crop_size
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                crop = _crop_3d(volume, start=(i * cell_x, j * cell_y, 0), size=self.crop_size)
                crop = _resize_volume(crop, self.model_crop_size)
                crops.append(_random_flip_rotate_shift(crop, self.aug))
        return torch.stack(crops, dim=0).float()

    def _sub_crops_and_labels(self, volume: torch.Tensor):
        imgs, labels = [], []
        for _ in range(self.sw_batch_size):
            start_x, start_y, label = get_position_label_2d(
                crop_size=self.crop_size,
                nodule_size=self.nodule_size,
                grid_size=self.grid_size,
            )
            crop = _crop_3d(volume, start=(start_x, start_y, 0), size=self.crop_size)
            crop = _resize_volume(crop, self.model_crop_size)
            imgs.append(_random_flip_rotate_shift(crop, self.aug))
            labels.append(torch.from_numpy(label))
        return torch.stack(imgs, dim=0).float(), torch.stack(labels, dim=0).float()

    def __getitem__(self, index: int):
        base_idx = self.indices[index]
        item = self.base[base_idx]
        volume = _to_cx_y_z(item["source"])
        if tuple(volume.shape[1:]) != self.nodule_size:
            volume = _resize_volume(volume, self.nodule_size)
        crops = self._base_crops(volume)
        imgs, labels = self._sub_crops_and_labels(volume)
        return {
            "imgs": imgs,
            "crops": crops,
            "labels": labels,
            "uid": item.get("uid", base_idx),
            "path": item.get("path", ""),
            "filename": item.get("filename", ""),
        }
