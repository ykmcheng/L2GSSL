"""
scripts/train_utils/data.py
============================
Dataset factory and helpers shared by training scripts.
"""

from data.datasets.dataset_3d_duke import DUKE_Dataset3D
from data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from data.datasets.dataset_3d_mrnet import MRNet_Dataset3D


DATASET_REGISTRY = {
    'DUKE': DUKE_Dataset3D,
    'LIDC': LIDC_Dataset3D,
    'MRNet': MRNet_Dataset3D,
}


def get_dataset(name, split, **kwargs):
    """Create a dataset instance by name and split."""
    kwargs.pop('restrict_z', None)
    try:
        dataset_cls = DATASET_REGISTRY[name]
    except KeyError as exc:
        choices = ', '.join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unknown dataset: {name}. Available datasets: {choices}") from exc
    return dataset_cls(split=split, **kwargs)
