#!/usr/bin/env python3
"""VoCo-inspired pretraining on LIDC nodule crops.

This is an input-matched nodule-crop baseline for comparison with MST/L2GSSL.
It intentionally does not produce an MST-compatible DINOv2 slice-backbone checkpoint.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from baselines.voco.dataset import LIDCOriginalVoCoDataset, _parse_triplet
from baselines.voco.model import OriginalVoCoHead
from train_utils import is_main_process, setup_ddp


def adjust_learning_rate(optimizer, global_step, base_lr, warmup_steps, max_steps):
    if global_step < warmup_steps:
        lr = base_lr * float(global_step) / max(1, warmup_steps)
    else:
        progress = (global_step - warmup_steps) / max(1, max_steps - warmup_steps)
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def save_checkpoint(path: Path, model, optimizer, global_step: int, args):
    save_model = unwrap_model(model)
    payload = {
        "global_step": global_step,
        "state_dict": save_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    torch.save(payload, path)


def write_compat_report(path: Path, backbone_path: Path, model: OriginalVoCoHead, args):
    save_model = unwrap_model(model)
    backbone_sd = save_model.student_backbone_state_dict()
    lines = [
        "VoCo-Inspired LIDC Nodule-Crop Compatibility Report",
        "====================================================",
        f"checkpoint: {backbone_path}",
        f"fold: {args.fold}",
        f"backbone_type: 3D SwinUNETR/SwinViT VoCo-inspired student",
        f"input_unit: LIDC nodule crop",
        f"nodule_size: {args.nodule_size}",
        f"grid: {args.grid_size}x{args.grid_size}x1",
        f"crop_size: {args.crop_size} -> model_crop_size: {args.model_crop_size}",
        f"monai_swinunetr_pretrained: {'yes' if getattr(args, 'monai_swinunetr_pretrained', False) else 'no'}",
        f"monai_swinunetr_ckpt: {getattr(args, 'monai_swinunetr_ckpt', '')}",
        "monai_note: MONAI SwinUNETR SSL weights may include TCIA LIDC exposure; use this as medical-domain initialization analysis, not strict leakage-free comparison.",
        f"num_backbone_keys: {len(backbone_sd)}",
        "mst_dinov2_direct_compatible: no",
        "reason: this baseline uses a 3D SwinUNETR/SwinViT encoder, while MST main_train.py expects a DinoV2ClassifierSlice 2D slice encoder with slice_fusion.",
        "recommended_use: evaluate this checkpoint with a VoCo/3D-Swin downstream probe or finetune pipeline, and report it as an input-matched cross-architecture baseline.",
        "not_recommended: passing this checkpoint to scripts/main_train.py --init_backbone_ckpt for MST/DINOv2.",
        "",
        "example_keys:",
    ]
    lines.extend([f"  {k}" for k in list(backbone_sd.keys())[:20]])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="VoCo-inspired 3D pretraining on LIDC nodule crops")
    parser.add_argument("--data_root", type=str, default="/work/ykmchen1003/LIDC-IDRI/")
    parser.add_argument("--split_csv", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints/voco_nodule_lidc")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--limit_series", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--sw_batch_size", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=250000)
    parser.add_argument("--warmup_steps", type=int, default=5000)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--decay", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--opt", type=str, default="adamw", choices=["adamw", "adam", "sgd"])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_clip", action="store_true")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--feature_size", type=int, default=48)
    parser.add_argument("--projection_dim", type=int, default=2048)
    parser.add_argument("--dropout_path_rate", type=float, default=0.0)
    parser.add_argument("--use_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--monai_swinunetr_pretrained", action="store_true", help="Initialize the 3D SwinUNETR/SwinViT student backbone from a MONAI checkpoint, then copy it to the teacher.")
    parser.add_argument("--monai_swinunetr_ckpt", type=str, default="./pretrained_models/model_swinvit.pt")
    parser.add_argument("--nodule_size", type=str, default="224,224,32")
    parser.add_argument("--grid_size", type=int, default=4)
    parser.add_argument("--crop_size", type=str, default="56,56,32")
    parser.add_argument("--model_crop_size", type=str, default="64,64,64")
    args = parser.parse_args()

    runtime = setup_ddp(use_device_id=False)
    is_ddp = runtime.is_ddp
    local_rank = runtime.local_rank
    rank = runtime.rank
    world_size = runtime.world_size
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.backends.cudnn.benchmark = True
    device = runtime.device

    ckpt_dir = Path(args.checkpoint_dir)
    if is_main_process():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 60)
        print("VoCo-inspired LIDC nodule-crop pretraining")
        print(f"data_root     : {args.data_root}")
        print(f"fold          : {args.fold} (LIDC_Dataset3D split=pretrain, test excluded)")
        print(f"max_steps     : {args.max_steps}")
        print(f"batch/sw      : {args.batch_size}/{args.sw_batch_size}")
        print(f"nodule/grid   : {args.nodule_size} / {args.grid_size}x{args.grid_size}x1")
        print(f"crop/model    : {args.crop_size} -> {args.model_crop_size}")
        print(f"MONAI pretrained: {args.monai_swinunetr_pretrained}")
        if args.monai_swinunetr_pretrained:
            print(f"MONAI ckpt      : {args.monai_swinunetr_ckpt}")
        print(f"DDP           : {is_ddp} world_size={world_size}")
        print(f"checkpoint_dir: {ckpt_dir}")
        print("=" * 60)

    nodule_size = _parse_triplet(args.nodule_size, int)
    crop_size = _parse_triplet(args.crop_size, int)
    model_crop_size = _parse_triplet(args.model_crop_size, int)
    dataset = LIDCOriginalVoCoDataset(
        data_root=args.data_root,
        fold=args.fold,
        split_csv=args.split_csv,
        limit_series=args.limit_series,
        nodule_size=nodule_size,
        crop_size=crop_size,
        model_crop_size=model_crop_size,
        sw_batch_size=args.sw_batch_size,
        grid_size=args.grid_size,
        aug=True,
    )
    if is_main_process():
        effective_global_batch = args.batch_size * world_size
        approx_effective_epochs = (args.max_steps * effective_global_batch) / max(len(dataset), 1)
        print(
            f"dataset_size  : {len(dataset)} nodule crops | "
            f"global_batch={effective_global_batch} | "
            f"approx_effective_epochs={approx_effective_epochs:.2f}"
        )
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if is_ddp else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        drop_last=True,
    )

    model = OriginalVoCoHead(
        in_channels=1,
        feature_size=args.feature_size,
        spatial_dims=3,
        dropout_path_rate=args.dropout_path_rate,
        use_checkpoint=args.use_checkpoint,
        projection_dim=args.projection_dim,
        momentum=args.momentum,
    )

    if args.monai_swinunetr_pretrained:
        monai_ckpt = Path(args.monai_swinunetr_ckpt)
        if not monai_ckpt.is_file():
            raise FileNotFoundError(
                f"MONAI SwinUNETR checkpoint not found: {monai_ckpt}. "
                "Download example: wget -O ./pretrained_models/model_swinvit.pt "
                "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt"
            )
        load_report = model.load_monai_swinunetr_pretrained(str(monai_ckpt), map_location="cpu")
        if is_main_process():
            print("MONAI SwinUNETR pretrained enabled")
            print(f"MONAI ckpt: {monai_ckpt}")
            print(
                "MONAI load report: "
                f"loaded={load_report['loaded']} "
                f"skipped_missing={load_report['skipped_missing']} "
                f"skipped_shape={load_report['skipped_shape']} "
                f"skipped_blocked={load_report['skipped_blocked']}"
            )
            print(f"MONAI loaded sample: {load_report['loaded_sample']}")

    model = model.to(device)

    if is_ddp:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    if args.opt == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, amsgrad=True)
    elif args.opt == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.decay)

    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))
    global_step = 0
    epoch = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    while global_step < args.max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            if global_step >= args.max_steps:
                break
            t0 = time.time()
            imgs = batch["imgs"].to(device, non_blocking=True)
            crops = batch["crops"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if is_main_process() and global_step == 0:
                print(
                    "batch shapes: "
                    f"imgs={tuple(imgs.shape)} crops={tuple(crops.shape)} labels={tuple(labels.shape)} "
                    f"label_min={labels.min().item():.4f} label_max={labels.max().item():.4f} "
                    f"label_sum={labels.sum().item():.4f}"
                )

            lr = adjust_learning_rate(optimizer, global_step, args.lr, args.warmup_steps, args.max_steps)
            with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
                loss_dict = model(imgs, crops, labels)
                loss = loss_dict["loss"]

            scaler.scale(loss).backward()
            if args.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            unwrap_model(model).update_teacher()
            global_step += 1

            if is_main_process() and (global_step == 1 or global_step % args.log_interval == 0):
                peak = ""
                if device.type == "cuda":
                    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2
                    peak = f" | GPU Peak: {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB)"
                print(
                    f"[VoCo][step {global_step:06d}/{args.max_steps:06d}] "
                    f"loss={loss.item():.4f} pos={loss_dict['pos_loss'].item():.4f} "
                    f"neg={loss_dict['neg_loss'].item():.4f} base={loss_dict['base_loss'].item():.4f} "
                    f"lr={lr:.8f} time={time.time()-t0:.2f}s{peak}"
                )

            if is_main_process() and (global_step % args.save_interval == 0):
                save_checkpoint(ckpt_dir / "model_current_epoch.pt", model, optimizer, global_step, args)
                save_checkpoint(ckpt_dir / f"model_step{global_step}.pt", model, optimizer, global_step, args)
        epoch += 1

    if is_ddp:
        dist.barrier()
    if is_main_process():
        save_checkpoint(ckpt_dir / "model_final_epoch.pt", model, optimizer, global_step, args)
        save_model = unwrap_model(model)
        backbone_path = ckpt_dir / f"pretrain_voco_original_fold{args.fold}_swin_backbone.pth"
        torch.save(save_model.student_backbone_state_dict(), backbone_path)
        report_path = ckpt_dir / f"voco_mst_compat_report_fold{args.fold}.txt"
        write_compat_report(report_path, backbone_path, save_model, args)
        print(f"saved full checkpoint: {ckpt_dir / 'model_final_epoch.pt'}")
        print(f"saved 3D Swin backbone: {backbone_path}")
        print(f"wrote compatibility report: {report_path}")
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
