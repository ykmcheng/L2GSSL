"""
scripts/train_utils/callbacks.py
================================
Shared PyTorch Lightning callbacks for training scripts.
"""

from pathlib import Path
import torch
import pandas as pd
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.callbacks import TQDMProgressBar


class CleanProgressBar(TQDMProgressBar):
    """A cleaner progress bar that keeps one bar per epoch."""

    def init_validation_tqdm(self):
        bar = super().init_validation_tqdm()
        bar.leave = False
        return bar

    def init_train_tqdm(self):
        bar = super().init_train_tqdm()
        bar.leave = True
        return bar

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        print()

    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        mapping = {
            "train/loss_epoch":  "Tr_Loss",
            "train/AUC_ROC":     "Tr_AUC",
            "train/ACC":         "Tr_ACC",
            "val/loss_epoch":    "Val_Loss",
            "val/AUC_ROC":       "Val_AUC",
            "val/ACC":           "Val_ACC",
        }
        clean = {}
        for full_key, short_name in mapping.items():
            if full_key in items:
                val = items[full_key]
                clean[short_name] = round(val, 3) if isinstance(val, float) else val
        return clean


class MemorySummaryCallback(Callback):
    """Print CUDA memory summary after the first batch of the first epoch."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == 0 and trainer.current_epoch == 0:
            print(f"\n{'='*30} CUDA Memory Summary (Batch 0 End) {'='*30}")
            try:
                print(torch.cuda.memory_summary())
            except Exception as e:
                print(f"  (Could not generate memory summary: {e})")
            print(f"{'='*80}\n")


class ValCurveCSVCallback(Callback):
    """Records per-epoch validation metrics to a CSV file for curve plotting."""

    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = Path(csv_path)
        self.records = []

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        logged = trainer.callback_metrics
        self.records.append({
            'epoch': trainer.current_epoch,
            'val_AUC_ROC': logged.get('val/AUC_ROC', float('nan')),
            'val_loss': logged.get('val/loss_epoch', float('nan')),
            'train_AUC_ROC': logged.get('train/AUC_ROC', float('nan')),
            'train_loss': logged.get('train/loss_epoch', float('nan')),
        })

    def on_fit_end(self, trainer, pl_module):
        if self.records:
            df = pd.DataFrame(self.records)
            for col in df.columns:
                df[col] = df[col].apply(lambda x: x.item() if hasattr(x, 'item') else x)
            df.to_csv(self.csv_path, index=False)
            print(f"📈 Validation curve saved to {self.csv_path}")
