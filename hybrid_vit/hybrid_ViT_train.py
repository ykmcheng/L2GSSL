import argparse
import time
from pathlib import Path
from datetime import datetime
import wandb 
import torch
import os
import timm
import numpy as np
import pandas as pd
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from hybrid_vit.models import CLHybridViT, HybridViT3DClassifier
from torchmetrics.classification import BinaryAUROC


def load_pretrained_backbone(model: HybridViT3DClassifier, ckpt_path: str):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # checkpoint format: {"backbone": ..., "model": ..., "optimizer": ..., ...}
    if isinstance(sd, dict) and "backbone" in sd:
        sd = sd["backbone"]
    missing, unexpected = model.ssl_backbone.backbone.load_state_dict(sd, strict=False)
    print(f"Loaded backbone from {ckpt_path}")
    print(f"  missing  ({len(missing)}): {missing[:10]}")
    print(f"  unexpected ({len(unexpected)}): {unexpected[:10]}")

@torch.no_grad()
def run_val(model, val_loader, loss_fn, device, compute_auc=True):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    all_prob = []
    all_y = []

    for batch in val_loader:
        x = batch["source"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True).long()  # <- ?éµï¼long

        logits = model(x)  # [B, 2]
        loss = loss_fn(logits, y)

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()

        if compute_auc:
            prob_pos = logits.softmax(dim=1)[:, 1].detach().float().cpu()
            all_prob.append(prob_pos)
            all_y.append(y.detach().cpu())

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)

    if compute_auc:
        prob = torch.cat(all_prob).numpy()
        yy = torch.cat(all_y).numpy()
        # sklearn.metrics.roc_auc_score
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(yy, prob) if len(np.unique(yy)) > 1 else float("nan")
        return avg_loss, acc, auc

    return avg_loss, acc

import torch
from pathlib import Path

def validate_and_early_stop(
    *,
    model,
    val_loader,
    loss_fn,
    device,
    epoch: int,
    global_step: int,
    epoch_loss: float,
    epoch_acc: float,
    monitor: str,
    best: float,
    bad_epochs: int,
    patience: int,
    min_delta: float,
    path_run_dir: Path,
    optimizer=None,
    save_name: str = "best.pth",
    last_name: str = "last.pth",   # ???°å?ï¼last checkpoint æªå?
    use_wandb: bool = True,
):

    val_loss, val_acc, val_auc = run_val(model, val_loader, loss_fn, device, compute_auc=True)

    # log + print
    if use_wandb:
        wandb.log({"val/loss": val_loss, "val/acc": val_acc, "val/auc": val_auc, "epoch": epoch}, step=global_step)
    print(
        f"[epoch {epoch}] "
        f"train_loss={epoch_loss:.4f} train_acc={epoch_acc:.4f} | "
        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_auc={val_auc:.4f}"
    )
    

    # ???å? lastï¼æ???epoch è¦è?ä¸æ¬¡ï?
    last_path = Path(path_run_dir) / last_name
    last_payload = {
        "model": model.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "train_loss": epoch_loss,
        "train_acc": epoch_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_auc": val_auc,
    }
    if optimizer is not None:
        last_payload["optimizer"] = optimizer.state_dict()
    torch.save(last_payload, last_path)

    # decide improvement
    if monitor == "val_loss":
        current = val_loss
        improved = current < best - min_delta
    elif monitor == "val_acc":
        current = val_acc
        improved = current > best + min_delta
    elif monitor == "val_auc":
        current = val_auc
        improved = current > best + min_delta
    else:
        raise ValueError(f"monitor must be 'val_loss', 'val_acc', or 'val_auc', got: {monitor}")

    if improved:
        best = current
        bad_epochs = 0
        best_path = Path(path_run_dir) / save_name

        best_payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": epoch_loss,
            "train_acc": epoch_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "best_metric": best,
            "monitor": monitor,
        }
        if optimizer is not None:
            best_payload["optimizer"] = optimizer.state_dict()
        torch.save(best_payload, best_path)

        if use_wandb:
            wandb.log({"best/metric": best, "best/epoch": epoch}, step=global_step)
    else:
        bad_epochs += 1

    stop = bad_epochs >= patience
    if stop:
        print(f"Early stopping at epoch {epoch}. Best({monitor})={best:.6f}")

    return stop, best, bad_epochs, val_loss, val_acc, val_auc



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--init_backbone_ckpt', type=str, default=None, help='path to backbone_final.ckpt exported by pretrain')
    parser.add_argument('--label_fraction', type=float, default=1.0, help='Label fraction in (0, 1].')
    parser.add_argument('--label_seed', type=int, default=0, help='å­é??½æ¨£?¨ç??¨æ?ç¨®å?')
    parser.add_argument('--freeze_mode', type=str, default='none', choices=['none', 'encoder', 'backbone'],
        help="none: ä¸å?ï¼encoder: ?ªå? DINO encoder(+bottleneck)ï¼backbone: encoder + slice_fusion(+pos_emb/cls_token)")
    parser.add_argument('--base_lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--min_delta', type=float, default=1e-4)
    parser.add_argument('--monitor', type=str, default='val_auc', choices=['val_loss','val_acc','val_auc'])
    parser.add_argument('--probe_level', type=str, default='vit', choices=['vit', 'cnn'],
        help="Which features to probe: 'vit' (default) or 'cnn' (intra-slice features)")
    parser.add_argument('--path_root_output', type=str, default='./runs', help="Root output path")
    parser.add_argument('--data_root', type=str, default='/data/LIDC-IDRI/', help='LIDC root containing preprocessed/splits/split.csv')
    parser.add_argument('--fold', type=int, default=0, help='LIDC fold to use for train/val split')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    args = parser.parse_args()

    #------------ Settings/Defaults ----------------
    current_time = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    path_run_dir = Path(args.path_root_output) / f'HybridViT_finetune_{current_time}'
    path_run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
        # ---- W&B init ----
    wandb.init(
        project='HybridViT_finetune',
        name=f"finetune_{current_time}",
        config={
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "fold": args.fold,
            "data_root": args.data_root,
            "optimizer": "AdamW",
            "lr_backbone": 2e-5,
            "lr_head": 2e-4,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "model": "CLHybridViT",
        }
    )



    ds_train = LIDC_Dataset3D(
        path_root=args.data_root,
        fold=args.fold,
        split='train',
        fraction=args.label_fraction,
        fraction_seed=args.label_seed,
        transform=None,             
        image_resize=None,
        to_tensor=True,  
    )   
    ds_val = LIDC_Dataset3D(
        path_root=args.data_root,
        fold=args.fold,
        split='val',
        transform=None,             
        image_resize=None,
        to_tensor=True,  
    )

    train_loader = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    #model = timm.create_model('maxvit_tiny_rw_224', pretrained=False, num_classes=100)

    num_classes = 2  # LIDC malignant classification
    model = HybridViT3DClassifier(num_classes=num_classes, two_steps=False,
                                  slice_agg="mean", probe_level=args.probe_level).to(device)

    if args.init_backbone_ckpt:
        load_pretrained_backbone(model, args.init_backbone_ckpt)

    # ------------ Freeze Mode ----------------
    if args.freeze_mode == 'encoder':
        # Freeze CNN encoder; keep ViT stages and classifier trainable.
        for name, p in model.named_parameters():
            if ('backbone.stem' in name or
                'backbone.stages.0' in name or
                'backbone.stages.1' in name):
                p.requires_grad = False
        frozen = sum(1 for p in model.parameters() if not p.requires_grad)
        trainable = sum(1 for p in model.parameters() if p.requires_grad)
        print(f"[freeze_mode=encoder] frozen={frozen}, trainable={trainable}")

    elif args.freeze_mode == 'backbone':
        # ?ç??´å?backbone (stem + all stages)ï¼åª??classifier ?¯è?ç·?(linear probe)
        for name, p in model.named_parameters():
            if 'ssl_backbone' in name:
                p.requires_grad = False
        frozen = sum(1 for p in model.parameters() if not p.requires_grad)
        trainable = sum(1 for p in model.parameters() if p.requires_grad)
        print(f"[freeze_mode=backbone] frozen={frozen}, trainable={trainable}")

    else:
        print("[freeze_mode=none] all parameters trainable")

    head_params = []
    backbone_params = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "head" in n or "classifier" in n:
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = torch.optim.AdamW(
    [{"params": backbone_params, "lr": 2e-5, "weight_decay": args.weight_decay},
        {"params": head_params, "lr": 2e-4, "weight_decay": args.weight_decay},]
        )
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    model.eval()
    with torch.no_grad():
        x_dummy = torch.randn(2, 1, 24, 224, 224, device=device)
        _ = model(x_dummy)

    wandb.watch(model, log="gradients", log_freq=200)
    del x_dummy

    # ------------ Training Loop ----------------
    best = float("inf") if args.monitor == "val_loss" else -float("inf")
    bad_epochs = 0
    global_step = 0
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=="cuda"))
    total_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()

        running_loss = 0.0
        correct = 0
        total = 0

        for step, batch in enumerate(train_loader, 1):
            x = batch['source']
            y = batch['target']
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # --- forward: ?è£¡?è¨­ model(x) ??logits ---
            with torch.amp.autocast(device_type=device.type, enabled=(device.type=="cuda")):
                logits = model(x)  # <- å¦æ?ä½?model ä¸æ¯??logitsï¼è??ä??¢ãä?ä¸å®è??¹ç??°æ¹??                loss = loss_fn(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # stats
            running_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()

            # log step metrics
            if step % 200 == 0:
                lr_backbone = optimizer.param_groups[0]["lr"]
                lr_head = optimizer.param_groups[1]["lr"]
                wandb.log(
                    {
                        "train/loss_step": loss.item(),
                        "train/lr_backbone": lr_backbone,
                        "train/lr_head": lr_head,
                        "epoch": epoch,
                    },
                    step=global_step
                )
                print(f"[epoch {epoch}][step {step}/{len(train_loader)}] "
                      f"loss={loss.item():.4f} acc={correct/total:.4f} "
                      f"lr_bb={lr_backbone:.2e} lr_hd={lr_head:.2e}")
            global_step += 1

        # epoch metrics
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / max(total, 1)

        wandb.log(
            {
                "train/loss_epoch": epoch_loss,
                "train/acc_epoch": epoch_acc,
                "epoch": epoch,
            },
            step=global_step
        )

        # --- epoch timing ---
        epoch_time = time.time() - epoch_start
        elapsed_total = time.time() - total_train_start
        if device.type == "cuda":
            gpu_peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        else:
            gpu_peak_mem = 0.0

        wandb.log({
            "epoch_time_sec": epoch_time,
            "elapsed_total_sec": elapsed_total,
            "gpu_peak_mem_gb": gpu_peak_mem,
        }, step=global_step)

        print(f"[epoch {epoch}] loss={epoch_loss:.4f} acc={epoch_acc:.4f} | "
              f"time={epoch_time:.1f}s total={elapsed_total:.1f}s gpu_peak={gpu_peak_mem:.2f}GB")
        
        # --- validate + early stop ---
        stop, best, bad_epochs, val_loss, val_acc, val_auc = validate_and_early_stop(
            model=model,
            val_loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            global_step=global_step,
            epoch_loss=epoch_loss,
            epoch_acc=epoch_acc,
            monitor=args.monitor,          # "val_loss" or "val_acc"
            best=best,
            bad_epochs=bad_epochs,
            patience=args.patience,
            min_delta=args.min_delta,
            path_run_dir=path_run_dir,
            optimizer=optimizer,
            save_name="best.pth",
            last_name="last.pth",
            use_wandb=True,
        )

        if stop:
            ckpt_path = path_run_dir / f"epoch_{epoch}.pth"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}, ckpt_path)
            break

    # --- Final timing summary ---
    total_time = time.time() - total_train_start
    print(f"\n{'='*60}")
    print(f"  Total fine-tune time: {total_time:.1f}s ({total_time/3600:.2f}h)")
    print(f"{'='*60}")
    wandb.log({
        "total_finetune_time_sec": total_time,
        "total_finetune_time_hours": total_time / 3600,
    })
    wandb.finish()
