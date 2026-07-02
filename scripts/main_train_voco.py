#!/usr/bin/env python3
"""Train a VoCo 3D SwinUNETR downstream classifier on LIDC."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import wandb

from train_utils import (
    DownstreamRunConfig,
    build_callbacks,
    build_downstream_dataset_bundle,
    build_downstream_model,
    build_trainer,
    build_wandb_logger,
    configure_cuda_runtime,
    monitor_for_benchmark,
    parse_triplet,
    seed_everything,
)


def build_parser():
    parser = argparse.ArgumentParser(description="VoCo 3D SwinUNETR downstream train on LIDC")
    parser.add_argument("--data_root", type=str, default="/work/ykmchen1003/LIDC-IDRI/")
    parser.add_argument("--init_backbone_ckpt", type=str, default=None)
    parser.add_argument("--label_fraction", type=float, default=1.0)
    parser.add_argument("--label_seed", type=int, default=0)
    parser.add_argument("--freeze_mode", type=str, default="backbone", choices=["backbone", "none"])
    parser.add_argument("--base_lr", type=float, default=None)
    parser.add_argument("--backbone_lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--diff_lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--path_root_output", type=str, default="./runs_voco_downstream_lidc")
    parser.add_argument("--based_benchmark", type=str, default="AUC_ROC", choices=["AUC_ROC", "Val_Loss"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min_delta", type=float, default=0.001)
    parser.add_argument("--no_early_stopping", action="store_true")
    parser.add_argument("--save_last", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--feature_size", type=int, default=48)
    parser.add_argument("--projection_dim", type=int, default=2048)
    parser.add_argument("--model_input_size", type=str, default="64,64,64")
    parser.add_argument("--nodule_size", type=str, default="224,224,32")
    parser.add_argument("--use_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dropout_path_rate", type=float, default=0.0)
    return parser


def main():
    args = build_parser().parse_args()

    seed_everything(args.label_seed)
    configure_cuda_runtime(cuda_alloc_conf="expandable_segments:True,max_split_size_mb:128")

    base_lr = args.base_lr
    if base_lr is None:
        base_lr = 1e-4 if args.freeze_mode == "backbone" else 1e-5

    current_time = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_name = f"VoCoSwinClassifier_{args.freeze_mode}_{current_time}"
    run_cfg = DownstreamRunConfig(
        dataset="LIDC",
        model="VoCoSwinClassifier",
        output_root=Path(args.path_root_output),
        run_name=run_name,
        fold=args.fold,
        label_fraction=args.label_fraction,
        label_seed=args.label_seed,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    path_run_dir = run_cfg.run_dir
    path_run_dir.mkdir(parents=True, exist_ok=True)

    nodule_size = parse_triplet(args.nodule_size)
    bundle = build_downstream_dataset_bundle(
        dataset="LIDC",
        fold=args.fold,
        label_fraction=args.label_fraction,
        label_seed=args.label_seed,
        batch_size=args.batch_size,
        workers=args.workers,
        train_kwargs={
            "path_root": args.data_root,
            "image_crop": nodule_size,
        },
        val_kwargs={
            "path_root": args.data_root,
            "image_crop": nodule_size,
        },
    )
    ds_train, ds_val, dm = bundle.train, bundle.val, bundle.datamodule

    model = build_downstream_model(
        "VoCoSwinClassifier",
        voco_kwargs={
            "in_ch": 1,
            "out_ch": 2,
            "feature_size": args.feature_size,
            "projection_dim": args.projection_dim,
            "model_input_size": parse_triplet(args.model_input_size),
            "use_checkpoint": args.use_checkpoint,
            "dropout_path_rate": args.dropout_path_rate,
            "freeze_mode": args.freeze_mode,
            "diff_lr": args.diff_lr,
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
            "optimizer_kwargs": {"lr": base_lr, "weight_decay": args.weight_decay},
        },
    )
    if args.init_backbone_ckpt:
        model.load_backbone_from_ckpt(args.init_backbone_ckpt)

    monitor = monitor_for_benchmark(args.based_benchmark)
    log_every_n_steps = max(1, min(50, max(1, len(ds_train) // max(args.batch_size, 1) // 2)))
    logger = build_wandb_logger(project="Classifier_LIDC_VoCo", name=run_name)
    callbacks, checkpointing = build_callbacks(
        run_dir=path_run_dir,
        monitor=monitor,
        patience=args.patience,
        min_delta=args.min_delta,
        no_early_stopping=args.no_early_stopping,
    )
    trainer = build_trainer(
        run_dir=path_run_dir,
        callbacks=callbacks,
        logger=logger,
        accum_steps=args.accum_steps,
        epochs=args.epochs,
        log_every_n_steps=log_every_n_steps,
        val_batches=min(len(ds_val), 200),
    )

    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n" + "=" * 60)
    print("  VoCo Downstream Training")
    print("=" * 60)
    print(f"  Train samples:  {len(ds_train)}")
    print(f"  Val samples:    {len(ds_val)}")
    print(f"  Batch size:     {args.batch_size} (accumulation steps: {args.accum_steps})")
    print(f"  Epochs:         {args.epochs}")
    print(f"  Label fraction: {args.label_fraction}")
    print(f"  Fold:           {args.fold}")
    print(f"  Label seed:     {args.label_seed}")
    print(f"  Freeze mode:    {args.freeze_mode}")
    print(f"  Trainable:      {n_tr}/{n_all} ({n_tr / max(n_all, 1):.1%})")
    print(f"  Base LR:        {base_lr}")
    print(f"  Backbone ckpt:  {args.init_backbone_ckpt or 'None (random init)'}")
    print(f"  Model input:    {args.model_input_size}")
    print(f"  Benchmark:      {args.based_benchmark} ({monitor.metric})")
    print(f"  Output dir:     {path_run_dir}")
    print("=" * 60 + "\n")

    trainer.fit(model, datamodule=dm)

    to_save_path = checkpointing.last_model_path if args.save_last else checkpointing.best_model_path
    print(f"\n  Registering model for prediction: {to_save_path}")
    model.save_best_checkpoint(path_run_dir, to_save_path)

    best_score = checkpointing.best_model_score
    best_score_str = "NA" if best_score is None else f"{best_score:.4f}"
    print("\n" + "=" * 60)
    print("  VoCo Training Complete")
    print(f"  Final Model Path: {to_save_path}")
    print(f"  Best {monitor.metric} found: {best_score_str}")
    print("=" * 60 + "\n")
    wandb.finish(quiet=True)


if __name__ == "__main__":
    main()
