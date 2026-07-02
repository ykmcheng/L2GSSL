# L2GSSL

L2GSSL is a 3D medical image learning codebase for slice-level and volume-level 
self-supervised representation learning, with support for downstream classification, 
multiple backbone variants such as MST and HybridViT, and baseline comparisons against methods such as VoCo.

This repository keeps source code, preprocessing utilities, and reproducible
example commands. Training outputs such as checkpoints, logs, W&B runs, result
CSVs, and medical image data are intentionally excluded from version control.

## Setup

Clone the repository and create the environment:

```bash
git clone <your-l2gssl-repo-url>
cd L2GSSL
conda env create -f environment.yaml
conda activate L2GSSL
pip install -e .
```

Alternatively, install with pip requirements:

```bash
pip install -r requirements.txt
pip install -e .
```

## Data

Dataset implementations live in `data/datasets`, and datamodule helpers live in
`data/datamodules`.

Supported public dataset paths are expected to be prepared before training:

- LIDC-IDRI
- DUKE breast cancer MRI
- MRNet
- Optional LNDb external-test data in LIDC-style layout

Preprocessing scripts are under `scripts/preprocessing`. Add new datasets by
creating a dataset class in `data/datasets` and registering it in the dataset
factory used by `scripts/train_utils/data.py` or the relevant training script.

## Training Entrypoints

Main L2GSSL/MST-style SSL pretraining:

```bash
bash examples/pretrain_lidc_vicreg.sh
```

Downstream finetuning or linear probing:

```bash
bash examples/finetune_lidc_dinov2.sh
```

Prediction and evaluation:

```bash
bash examples/predict_lidc.sh
```

VoCo baseline pretraining:

```bash
bash examples/voco_pretrain_lidc.sh
```

HybridViT experiments:

```bash
bash examples/hybrid_vit_pretrain_lidc.sh
```

The example scripts use environment variables such as `DATA_ROOT`, `RUN_ROOT`,
`CHECKPOINT_ROOT`, and `WANDB_MODE` so they can run on different machines without
hard-coded personal paths.

Full experiment batch scripts live under:

- `examples/experiments/pretrain/`: SSL pretraining comparisons and ablations.
- `examples/experiments/downstream/`: downstream finetune, linear-probe,
  external-evaluation, and VoCo downstream batches.

These scripts are reproducible experiment entrypoints. They may create local
outputs under ignored run, checkpoint, evaluation, log, or result directories;
those generated artifacts should not be committed to GitHub.

Note that the scripts in `examples/experiments/pretrain/` were written for
HPC-style batch runs. They include cluster-oriented defaults such as multi-GPU
launch settings, SLURM-derived environment variables, and site-specific data or
output paths. If you want to run them directly on another machine, review and
adjust `DATA_ROOT`, checkpoint/output directories, GPU counts, node settings,
ports, and launcher commands before starting the job.

## Important Scripts

- `scripts/main_pretrain.py`: SSL pretraining for DINOv2/L2GSSL-style models.
- `scripts/main_train.py`: downstream training for ResNet, ResNetSliceTrans, and
  DinoV2ClassifierSlice.
- `scripts/main_predict.py`: prediction, metrics, attention maps, and optional
  segmentation evaluation.
- `scripts/main_voco.py`: VoCo-inspired 3D SwinUNETR/SwinViT pretraining
  baseline.
- `scripts/main_train_voco.py`: downstream training for the VoCo baseline.
- `hybrid_vit/hybrid_ViT_pretrain.py`: HybridViT SSL pretraining experiment.
- `hybrid_vit/hybrid_ViT_train.py`: HybridViT downstream finetuning.
- `hybrid_vit/hybrid_ViT_eval.py`: HybridViT checkpoint evaluation.
- `scripts/analysis/`: result aggregation and plotting utilities.

## Code Layout

- `mst/`: main L2GSSL/MST model components.
- `data/`: dataset implementations and datamodule helpers.
- `baselines/voco/`: VoCo-style SwinUNETR/SwinViT baseline modules.
- `scripts/train_utils/`: shared runtime, dataset, checkpoint, and training helpers.

## Outputs

Generated artifacts are not committed to GitHub. Keep them in ignored locations
such as:

- `runs/`
- `results/`
- `wandb/`
- `checkpoints/`
- `eval_out/`
- `exp/`
- `pretrain_exp/`

Large medical images and model weights (`*.nii.gz`, `*.npy`, `*.pth`, `*.ckpt`,
and similar files) should stay outside version control.
