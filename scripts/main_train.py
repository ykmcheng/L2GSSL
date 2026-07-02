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
    freeze_for_finetune,
    init_backbone_from_ckpt,
    monitor_for_benchmark,
    seed_everything,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['DUKE', 'LIDC', 'MRNet'])
    parser.add_argument('--model', type=str, required=True, choices=['ResNet', 'ResNetSliceTrans', 'DinoV2ClassifierSlice'])
    parser.add_argument('--init_backbone_ckpt', type=str, default=None, help='path to backbone_final.ckpt exported by pretrain')
    parser.add_argument('--dinov2_pretrained_container', action='store_true',
        help='For DinoV2ClassifierSlice downstream runs, initialize the model container with official DINOv2 weights before loading init_backbone_ckpt. This preserves the DINOv2 37x37 pos_embed shape used by DINO-initialized SSL checkpoints and avoids downstream pos_embed resizing.')
    parser.add_argument('--label_fraction', type=float, default=1.0, help='Label fraction in (0, 1].')
    parser.add_argument('--label_seed', type=int, default=0, help='Random seed for label fraction sampling.')
    parser.add_argument('--freeze_mode', type=str, default='none', choices=['none', 'encoder', 'backbone'])
    parser.add_argument('--base_lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--path_root_output', type=str, default='./runs', help="Root output path")
    parser.add_argument('--based_benchmark', type=str, default='AUC_ROC', required=True, choices=['AP', 'AUC_ROC', 'Val_Loss'],
        help="Using which benchmark metric as the base for checkpointing and early stopping")
    parser.add_argument('--epochs', type=int, default=50, help='Maximum number of epochs to train')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing epsilon')
    parser.add_argument('--head_type', type=str, default='linear', choices=['linear', 'cosine', 'mlp'], help='Classifier head type')
    parser.add_argument('--head_scale', type=float, default=20.0, help='Temperature scale for cosine classifier')
    parser.add_argument('--slice_fusion', type=str, default='transformer', choices=['transformer', 'average', 'linear'], help='Slice fusion mechanism')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--min_delta', type=float, default=0.001, help='Early stopping min delta')
    parser.add_argument('--save_last', action='store_true', help='Use the last model instead of best for prediction registration')
    parser.add_argument('--no_early_stopping', action='store_true', help='Disable early stopping')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size for training')
    parser.add_argument('--accum_steps', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--workers', type=int, default=4, help='Number of dataloader workers')
    parser.add_argument('--fold', type=int, default=0, help='Dataset fold for cross-validation splits')
    return parser


def main():
    args = build_parser().parse_args()

    seed_everything(args.label_seed)
    configure_cuda_runtime(cuda_alloc_conf="expandable_segments:True,max_split_size_mb:128")

    current_time = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_name = f'{args.model}_{args.slice_fusion}_{args.head_type}_{current_time}'
    run_cfg = DownstreamRunConfig(
        dataset=args.dataset,
        model=args.model,
        output_root=Path(args.path_root_output),
        run_name=run_name,
        fold=args.fold,
        label_fraction=args.label_fraction,
        label_seed=args.label_seed,
        batch_size=args.batch_size,
        workers=args.workers,
        pin_memory=True,
    )
    path_run_dir = run_cfg.run_dir
    path_run_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_downstream_dataset_bundle(
        dataset=args.dataset,
        fold=args.fold,
        label_fraction=args.label_fraction,
        label_seed=args.label_seed,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    ds_train, ds_val, dm = bundle.train, bundle.val, bundle.datamodule

    use_pretrained_container = args.dinov2_pretrained_container and args.model == 'DinoV2ClassifierSlice'
    model = build_downstream_model(
        args.model,
        pretrained=use_pretrained_container,
        diff_lr=True,
        slice_fusion=args.slice_fusion,
        head_type=args.head_type,
        head_scale=args.head_scale,
        label_smoothing=args.label_smoothing,
    )

    if args.init_backbone_ckpt:
        init_backbone_from_ckpt(model, args.init_backbone_ckpt)
    if args.freeze_mode != 'none':
        freeze_for_finetune(model, args.freeze_mode)

    monitor = monitor_for_benchmark(args.based_benchmark)
    log_every_n_steps = max(1, min(50, len(ds_train) // args.batch_size // 2))
    logger = build_wandb_logger(project=f'Classifier_{args.dataset}', name=type(model).__name__)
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
        precision='16-mixed',
    )

    print("\n" + "=" * 60)
    print("  Fine-tune Training")
    print("=" * 60)
    print(f"  Model:          {type(model).__name__}")
    print(f"  Dataset:        {args.dataset}")
    print(f"  Train samples:  {len(ds_train)}")
    print(f"  Val samples:    {len(ds_val)}")
    print(f"  Batch size:     {args.batch_size} (accumulation steps: {args.accum_steps})")
    print(f"  Workers:        {args.workers}")
    print(f"  Epochs:         {args.epochs}")
    print(f"  Label fraction: {args.label_fraction}")
    print(f"  Fold:           {args.fold}")
    print(f"  Label seed:     {args.label_seed}")
    print(f"  Freeze mode:    {args.freeze_mode}")
    print(f"  Backbone ckpt:  {args.init_backbone_ckpt or 'None (random init)'}")
    print(f"  DINO container: {use_pretrained_container}")
    print(f"  Benchmark:      {args.based_benchmark} ({monitor.metric})")
    print(f"  Output dir:     {path_run_dir}")
    print(f"  Log interval:   every {log_every_n_steps} steps")
    print("=" * 60 + "\n")

    trainer.fit(model, datamodule=dm)

    to_save_path = checkpointing.last_model_path if args.save_last else checkpointing.best_model_path
    print(f"\n  Registering model for prediction: {to_save_path}")
    model.save_best_checkpoint(path_run_dir, to_save_path)

    best_score = checkpointing.best_model_score
    best_score_str = "NA" if best_score is None else f"{best_score:.4f}"
    print("\n" + "=" * 60)
    print("  Training Complete")
    print(f"  Final Model Path: {to_save_path}")
    print(f"  Best {monitor.metric} found: {best_score_str}")
    print("=" * 60 + "\n")

    wandb.finish(quiet=True)


if __name__ == "__main__":
    main()
