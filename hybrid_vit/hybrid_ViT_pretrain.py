import signal
import time
import torch
import wandb 
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import argparse
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

from hybrid_vit.vicreg_loss import (LARS, exclude_bias_and_norm, VICRegLoss, adjust_learning_rate,
                                     SimSiamPredictor, SimSiamLoss,
                                     MomentumEncoder, MoCov2Loss)
from hybrid_vit.models import CLHybridViT
from data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from data.datasets.dataset_contrastive import CL_Module
from data.datasets.dataset_aug_for_contrastive import view_aug, make_post_tensor 
from data.datasets.dataset_paired_views import PairedTwoView


use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

def is_main_process():
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


@torch.no_grad()
def knn_evaluate(model, train_loader, val_loader, device, k=5):
    """
    ??frozen backbone ?å? featuresï¼å? KNN ?é???    
    train_loader / val_loader: 
        ?å³ dict ?å« 'source' (å½±å?) ??'target' (label)
        ?³ç´?¥ç¨ LIDC_Dataset3D ??DataLoader
    k: KNN ?é°å±æ¸
    """
    model.eval()

    # 1. ?å? train set features + labels
    train_feats, train_labels = [], []
    for batch in train_loader:
        x = batch["source"].to(device)
        y = batch["target"]
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            feat = model.forward_feat_one(x)["feat_global"]
        train_feats.append(feat.cpu())
        train_labels.append(y)

    train_feats = torch.cat(train_feats)           # [N_train, D]
    train_labels = torch.cat(train_labels).long()   # [N_train]

    # 2. ?å? val set features + labels
    val_feats, val_labels = [], []
    for batch in val_loader:
        x = batch["source"].to(device)
        y = batch["target"]
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            feat = model.forward_feat_one(x)["feat_global"]
        val_feats.append(feat.cpu())
        val_labels.append(y)

    val_feats = torch.cat(val_feats)
    val_labels = torch.cat(val_labels).long()

    # 3. KNN classification
    train_feats = F.normalize(train_feats, dim=1)
    val_feats = F.normalize(val_feats, dim=1)
    sim = val_feats @ train_feats.T                  # [N_val, N_train]
    topk_indices = sim.topk(k, dim=1).indices        # [N_val, k]
    topk_labels = train_labels[topk_indices]         # [N_val, k]
    pred = topk_labels.mode(dim=1).values            # majority vote

    acc = (pred == val_labels).float().mean().item()
    return acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    #parser.add_argument('--model', type=str, required=True, choices=['HybridViT'])
    parser.add_argument('--path_root_output', type=str, default='./runs', help="Root output path")
    parser.add_argument('--ssl_method', type=str, default='vicreg', choices=['vicreg', 'simsiam', 'moco'])
    parser.add_argument('--two_steps', action='store_true', help="Use two steps training")
    parser.add_argument('--fold', type=int, default=0, help="Dataset fold for pretraining and kNN evaluation")
    parser.add_argument('--data_root', type=str, default='/data/LIDC-IDRI/', help='LIDC root containing preprocessed/splits/split.csv')
    parser.add_argument('--batch_size', type=int, default=1,
                        help="Mini-batch size (e.g. 1 = one CT volume per iteration)")
    parser.add_argument('--num_epochs', type=int, default=100,
                        help="Total number of SSL pretraining epochs")
    parser.add_argument('--accum_steps', type=int, default=8,
                        help="Number of mini-batches to accumulate before computing "
                             "global VICReg and stepping the optimizer. "
                             "Effective batch = batch_size * accum_steps.")
    parser.add_argument('--knn_eval_interval', type=int, default=20,
                        help="Run KNN evaluation every N epochs (0 to disable)")
    parser.add_argument('--proj_dim', type=int, default=4096,
                        help="Projector hidden & output dim (4096 recommended, "
                             "2048 if VRAM is tight)")
    parser.add_argument('--grad_checkpoint', action='store_true',
                        help="Enable gradient checkpointing to reduce VRAM usage "
                             "(~30%% slower but ~50-70%% less activation memory)")
    parser.add_argument('--pretrained', action='store_true',
                        help="Initialize the HybridViT timm backbone from pretrained weights. Default: random init.")
    parser.add_argument('--phase1_epochs', type=int, default=30,
                        help="Phase 1 duration: local-only training (CNN)")
    parser.add_argument('--phase2_epochs', type=int, default=40,
                        help="Phase 2 duration: local+global training (CNN+ViT). "
                             "Phase 3 (global-only) = num_epochs - phase1 - phase2")
    parser.add_argument('--var_coeff', type=float, default=25.0,
                        help="VICReg variance coefficient (increase if std stays low)")
    args = parser.parse_args()

    #------------ Settings/Defaults ----------------
    current_time = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    path_run_dir = Path(args.path_root_output) / "LIDC" / f'HybridViT_{current_time}'
    path_run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')



    # ------------ SSL View Augmentation ----------------
    intensity1 = view_aug(gamma=True, bias=True, blur=True, affine=True, noise=True)
    intensity2 = view_aug(gamma=True, bias=True, blur=True, affine=True, noise=True)
    post = make_post_tensor(norm=None) 

    pretrain_ds = LIDC_Dataset3D(
        path_root=args.data_root,
        fold=args.fold,
        split='pretrain',
        transform=None,             
        image_resize=None,
        resample=None,
        to_tensor=False,  
    )
    paired = PairedTwoView(intensity1, intensity2)
    train_ssl = CL_Module(pretrain_ds, paired_view_maker=paired, include_target=False, return_none_on_bad=False, post=post)

    # ------------ KNN Evaluation Datasets (with labels) ----------------
    knn_train_ds = LIDC_Dataset3D(
        path_root=args.data_root, split='train', fold=args.fold,
        transform=None, image_resize=None,
        resample=None, to_tensor=True,
    )
    knn_val_ds = LIDC_Dataset3D(
        path_root=args.data_root, split='val', fold=args.fold,
        transform=None, image_resize=None,
        resample=None, to_tensor=True,
    )
    knn_train_loader = DataLoader(knn_train_ds, batch_size=2, shuffle=False,
                                  num_workers=2, drop_last=False)
    knn_val_loader = DataLoader(knn_val_ds, batch_size=2, shuffle=False,
                                num_workers=2, drop_last=False)


    pretrain_loader = DataLoader(
        train_ssl,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=False,
        persistent_workers=False,
        drop_last=True,
    )
    
    # ------------ Model & Optimizer ----------------
    print(f"HybridViT pretrained weights: {args.pretrained}")
    if args.two_steps:
        print(f"Using two steps training")
        model = CLHybridViT(two_steps=True, proj_dim=args.proj_dim, pretrained=args.pretrained,
                            use_checkpoint=args.grad_checkpoint).to(device)
    else:
        model = CLHybridViT(two_steps=False, proj_dim=args.proj_dim, pretrained=args.pretrained,
                            use_checkpoint=args.grad_checkpoint).to(device)
    if args.grad_checkpoint:
        print("Gradient checkpointing: ENABLED")
    model.summary()


    # ------------ Accumulation config ----------------
    K = args.accum_steps  # accumulate K mini-batches before global VICReg + optimizer.step()
    effective_bs = args.batch_size * K
    if args.two_steps:
        print(f"Gradient accumulation: K={K}, mini_bs={args.batch_size}, "
              f"effective_bs={effective_bs}")

    # optimizer setup
    if args.ssl_method == 'simsiam':
        # SimSiam: SGD with momentum, cosine LR, weight decay 1e-4
        # (predictor params will be added after loss_fn setup below)
        optimizer = None   # placeholder, created after simsiam_predictor init
        base_lr = 0.05     # SimSiam paper default
    else:
        # LARS lr scales with effective batch size (VICReg / MoCo)
        optimizer = LARS(
            model.parameters(), lr=0.2 * (effective_bs / 256),
            weight_decay=1e-6,
            weight_decay_filter=exclude_bias_and_norm,
            lars_adaptation_filter=exclude_bias_and_norm)
        base_lr = 0.2 * (effective_bs / 256)

    # loss function setup
    if args.ssl_method == 'vicreg':
        loss_fn = VICRegLoss(var_coeff=args.var_coeff).to(device)
        print(f"Using VICReg loss (sim=25, var={args.var_coeff}, cov=1)")
    elif args.ssl_method == 'simsiam':
        simsiam_predictor = SimSiamPredictor(dim=args.proj_dim).to(device)
        loss_fn = SimSiamLoss().to(device)
        # Now create SGD optimizer with model + predictor params
        optimizer = torch.optim.SGD(
            list(model.parameters()) + list(simsiam_predictor.parameters()),
            lr=base_lr, momentum=0.9, weight_decay=1e-4)
        print(f"Using SimSiam loss (proj_dim={args.proj_dim})")
        print(f"Using SGD optimizer for SimSiam (lr={base_lr}, wd=1e-4)")
    elif args.ssl_method == 'moco':
        moco_encoder = MomentumEncoder(model, m=0.999).to(device)
        loss_fn = MoCov2Loss(dim=args.proj_dim, queue_size=4096, temperature=0.2).to(device)
        print(f"Using MoCo v2 loss (proj_dim={args.proj_dim}, queue=4096, T=0.2)")

    # ------------ Training Loop ----------------
    num_epochs = args.num_epochs
    warmup_epochs = 10
    log_interval = 20
    steps_per_epoch = len(pretrain_loader)
    opt_steps_per_epoch = steps_per_epoch // K   # both paths use gradient accumulation
    global_step = 0
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=="cuda"))

    # ------------ W&B Logging ----------------
    ssl_tag = 'two_steps' if args.two_steps else args.ssl_method
    wandb.init(
        project="hybrid-vit-pretrain",
        name=f"{ssl_tag}_pretrain_{current_time}",
        config={
            **vars(args),
            "num_epochs": num_epochs,
            "warmup_epochs": warmup_epochs,
            "effective_bs": effective_bs,
            "amp_dtype": str(amp_dtype),
            "device": str(device),
        },
    )

    # ------------ Phase boundaries ----------------
    phase1_end = args.phase1_epochs                       # local only
    phase2_end = args.phase1_epochs + args.phase2_epochs  # local + global
    # phase 3 = [phase2_end, num_epochs)                  # global only
    print(f"Training schedule: "
          f"Phase1 (local) epoch 1-{phase1_end} | "
          f"Phase2 (local+global) epoch {phase1_end+1}-{phase2_end} | "
          f"Phase3 (global) epoch {phase2_end+1}-{num_epochs}")

    if device.type == "cuda":
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            x = torch.randn(1, 1, 24, 224, 224, device=device)
            _ = model(x, x)
        del x
        torch.cuda.empty_cache()

    # ------------ Graceful Ctrl+C ----------------
    _stop_requested = False
    def _sigint_handler(signum, frame):
        global _stop_requested
        if _stop_requested:
            print("\n  Force quit.")
            raise SystemExit(1)
        _stop_requested = True
        print("\n  ??Ctrl+C received. Will save checkpoint at end of this epoch...")
    signal.signal(signal.SIGINT, _sigint_handler)

    def save_checkpoint(tag, epoch_done):
        ckpt = {
            "backbone": model.backbone.state_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch_done,
            "global_step": global_step,
            "ssl_method": args.ssl_method,
        }
        if args.ssl_method == 'simsiam':
            ckpt["simsiam_predictor"] = simsiam_predictor.state_dict()
        elif args.ssl_method == 'moco':
            ckpt["moco_encoder"] = moco_encoder.state_dict()
            ckpt["moco_queue"] = loss_fn.state_dict()  # saves queue + queue_ptr

        p = path_run_dir / f"hybrid_ViT_{tag}.pth"
        torch.save(ckpt, p)
        print(f"  ??Saved checkpoint: {p}")
        return p

    # ------------ Timing Tracking ----------------
    total_train_start = time.time()
    phase_times = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}

    for epoch in range(num_epochs):

        model.train()
        epoch_start = time.time()
        epoch_samples = 0

        # --- determine current phase ---
        if args.two_steps:
            if epoch < phase1_end:
                phase = 1   # local only ??train CNN
            elif epoch < phase2_end:
                phase = 2   # local + global ??train CNN + ViT
            else:
                phase = 3   # global only ??train ViT
            if is_main_process() and (epoch == 0 or
                epoch == phase1_end or epoch == phase2_end):
                print(f">>> Entering Phase {phase} at epoch {epoch+1}")
        else:
            phase = 0


        # --- accumulators ---
        z_globals_1 = []
        z_globals_2 = []
        total_local_loss = 0.0
        accum_count = 0
        l_detail = None
        g_detail = None
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(pretrain_loader, 1):
            epoch_samples += args.batch_size
            if args.two_steps and accum_count == 0:
                accum_start = time.time()

            x1 = batch["view1"] if isinstance(batch, dict) else batch[0]
            x2 = batch["view2"] if isinstance(batch, dict) else batch[1]
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            if args.ssl_method == 'vicreg':

                if args.two_steps:

                    with torch.amp.autocast(device_type=device.type,
                                            enabled=(device.type=="cuda")):
                        out1 = model.forward_one(x1)
                        out2 = model.forward_one(x2)

                    # --- ONE-TIME DEBUG (first step only) ---
                    if global_step == 0 and accum_count == 0:
                        with torch.no_grad():
                            input_diff = (x1 - x2).abs().max().item()
                            zl1 = out1["z_local"].float()
                            zl2 = out2["z_local"].float()
                            output_diff = (zl1 - zl2).abs().max().item()
                            mse_val = F.mse_loss(zl1, zl2).item()
                            print(f"  [DEBUG] x1 vs x2 max diff:     {input_diff:.8f}")
                            print(f"  [DEBUG] z_local max diff:      {output_diff:.8f}")
                            print(f"  [DEBUG] z_local MSE (fp32):    {mse_val:.12f}")
                            print(f"  [DEBUG] z_local1 mean/std:     {zl1.mean():.6f} / {zl1.std():.6f}")
                            print(f"  [DEBUG] z_local2 mean/std:     {zl2.mean():.6f} / {zl2.std():.6f}")
                            print(f"  [DEBUG] z_local1 shape:        {zl1.shape}")
                            print(f"  [DEBUG] x1 shape:              {x1.shape}")
                    # =============================================
                    # Phase 1: LOCAL ONLY ??train CNN
                    # =============================================
                    if phase == 1:
                        with torch.amp.autocast(device_type=device.type,
                                                enabled=(device.type=="cuda")):
                            if accum_count == K - 1:
                                l_detail = loss_fn(out1["z_local"],
                                                   out2["z_local"],
                                                   return_details=True)
                                local_loss = l_detail["loss"] / K
                            else:
                                local_loss = loss_fn(out1["z_local"],
                                                     out2["z_local"]) / K

                        scaler.scale(local_loss).backward()
                        total_local_loss += local_loss.detach()
                        # don't store z_global ??ViT graph freed
                        accum_count += 1

                        if accum_count == K:
                            cur_lr = adjust_learning_rate(
                                optimizer, global_step, base_lr,
                                warmup_epochs, num_epochs, opt_steps_per_epoch)
                            scaler.step(optimizer)
                            scaler.update()
                            loss = total_local_loss
                            global_step += 1
                            opt_step_time = time.time() - accum_start
                            wandb.log({
                                "phase": 1,
                                "loss": loss.item(),
                                "local_loss": loss.item(),
                                "lr": cur_lr,
                                "opt_step_time_sec": opt_step_time,
                                "throughput_samples_per_sec": effective_bs / opt_step_time,
                            }, step=global_step)

                            if is_main_process() and (global_step % log_interval == 0):
                                print(
                                    f"[P1][epoch {epoch+1:03d}/{num_epochs:03d}] "
                                    f"[step {step:04d}/{steps_per_epoch:04d}] "
                                    f"[global {global_step:07d}] "
                                    f"lr={cur_lr:.6f} "
                                    f"loss={loss.item():.4f} | "
                                    f"L: inv={l_detail['inv']:.8f} "
                                    f"var={l_detail['var']:.4f} "
                                    f"std={l_detail['std_x']:.3f}")

                            total_local_loss = 0.0
                            accum_count = 0
                            optimizer.zero_grad(set_to_none=True)

                    # =============================================
                    # Phase 2: LOCAL + GLOBAL ??train CNN + ViT
                    # =============================================
                    elif phase == 2:
                        with torch.amp.autocast(device_type=device.type,
                                                enabled=(device.type=="cuda")):
                            if accum_count == K - 1:
                                l_detail = loss_fn(out1["z_local"],
                                                   out2["z_local"],
                                                   return_details=True)
                                local_loss = l_detail["loss"] / K
                            else:
                                local_loss = loss_fn(out1["z_local"],
                                                     out2["z_local"]) / K

                        scaler.scale(local_loss).backward()
                        total_local_loss += local_loss.detach()

                        z_globals_1.append(out1["z_global"])
                        z_globals_2.append(out2["z_global"])
                        accum_count += 1

                        if accum_count == K:
                            with torch.amp.autocast(device_type=device.type,
                                                    enabled=(device.type=="cuda")):
                                all_z1 = torch.cat(z_globals_1, dim=0)
                                all_z2 = torch.cat(z_globals_2, dim=0)
                                g_detail = loss_fn(all_z1, all_z2,
                                                   return_details=True)
                                global_loss = g_detail["loss"]

                            scaler.scale(global_loss).backward()

                            cur_lr = adjust_learning_rate(
                                optimizer, global_step, base_lr,
                                warmup_epochs, num_epochs, opt_steps_per_epoch)
                            scaler.step(optimizer)
                            scaler.update()
                            loss = total_local_loss + global_loss.detach()
                            global_step += 1
                            opt_step_time = time.time() - accum_start
                            wandb.log({
                                "phase": 2,
                                "loss": loss.item(),
                                "local_loss": float(total_local_loss),
                                "global_loss": global_loss.item(),
                                "lr": cur_lr,
                                "opt_step_time_sec": opt_step_time,
                                "throughput_samples_per_sec": effective_bs / opt_step_time,
                            }, step=global_step)

                            if is_main_process() and (global_step % log_interval == 0):
                                print(
                                    f"[P2][epoch {epoch+1:03d}/{num_epochs:03d}] "
                                    f"[step {step:04d}/{steps_per_epoch:04d}] "
                                    f"[global {global_step:07d}] "
                                    f"lr={cur_lr:.6f} "
                                    f"loss={loss.item():.4f} | "
                                    f"L: inv={l_detail['inv']:.8f} "
                                    f"var={l_detail['var']:.4f} "
                                    f"std={l_detail['std_x']:.3f} | "
                                    f"G: inv={g_detail['inv']:.8f} "
                                    f"var={g_detail['var']:.4f} "
                                    f"cov={g_detail['cov']:.4f} "
                                    f"std={g_detail['std_x']:.3f}")

                            del z_globals_1, z_globals_2
                            z_globals_1 = []
                            z_globals_2 = []
                            total_local_loss = 0.0
                            accum_count = 0
                            optimizer.zero_grad(set_to_none=True)

                    # =============================================
                    # Phase 3: GLOBAL ONLY ??train ViT
                    # =============================================
                    elif phase == 3:
                        # keep z_global (Graph B), free z_local (Graph A)
                        z_g1 = out1["z_global"]
                        z_g2 = out2["z_global"]
                        del out1, out2   # frees Graph A (CNN) memory

                        z_globals_1.append(z_g1)
                        z_globals_2.append(z_g2)
                        accum_count += 1

                        if accum_count == K:
                            with torch.amp.autocast(device_type=device.type,
                                                    enabled=(device.type=="cuda")):
                                all_z1 = torch.cat(z_globals_1, dim=0)
                                all_z2 = torch.cat(z_globals_2, dim=0)
                                g_detail = loss_fn(all_z1, all_z2,
                                                   return_details=True)
                                global_loss = g_detail["loss"]

                            scaler.scale(global_loss).backward()

                            cur_lr = adjust_learning_rate(
                                optimizer, global_step, base_lr,
                                warmup_epochs, num_epochs, opt_steps_per_epoch)
                            scaler.step(optimizer)
                            scaler.update()
                            loss = global_loss.detach()
                            global_step += 1
                            opt_step_time = time.time() - accum_start
                            wandb.log({
                                "phase": 3,
                                "loss": loss.item(),
                                "global_loss": loss.item(),
                                "lr": cur_lr,
                                "opt_step_time_sec": opt_step_time,
                                "throughput_samples_per_sec": effective_bs / opt_step_time,
                            }, step=global_step)

                            if is_main_process() and (global_step % log_interval == 0):
                                print(
                                    f"[P3][epoch {epoch+1:03d}/{num_epochs:03d}] "
                                    f"[step {step:04d}/{steps_per_epoch:04d}] "
                                    f"[global {global_step:07d}] "
                                    f"lr={cur_lr:.6f} "
                                    f"loss={loss.item():.4f} | "
                                    f"G: inv={g_detail['inv']:.8f} "
                                    f"var={g_detail['var']:.4f} "
                                    f"cov={g_detail['cov']:.4f} "
                                    f"std={g_detail['std_x']:.3f}")

                            del z_globals_1, z_globals_2
                            z_globals_1 = []
                            z_globals_2 = []
                            accum_count = 0
                            optimizer.zero_grad(set_to_none=True)

                else:
                    # no two_steps: end-to-end VICReg
                    # Accumulate embeddings, then compute VICReg on full batch (B=K)
                    # so that variance/covariance regularization is effective.
                    if accum_count == 0:
                        accum_start = time.time()

                    with torch.amp.autocast(device_type=device.type,
                                            enabled=(device.type=="cuda")):
                        out1, out2 = model(x1, x2)

                    z_globals_1.append(out1["z_global"])
                    z_globals_2.append(out2["z_global"])
                    accum_count += 1

                    if accum_count == K:
                        with torch.amp.autocast(device_type=device.type,
                                                enabled=(device.type=="cuda")):
                            all_z1 = torch.cat(z_globals_1, dim=0)
                            all_z2 = torch.cat(z_globals_2, dim=0)
                            g_detail = loss_fn(all_z1, all_z2,
                                               return_details=True)
                            loss = g_detail["loss"]

                        scaler.scale(loss).backward()

                        cur_lr = adjust_learning_rate(
                            optimizer, global_step, base_lr,
                            warmup_epochs, num_epochs, opt_steps_per_epoch)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1
                        opt_step_time = time.time() - accum_start
                        wandb.log({
                            "phase": 0,
                            "loss": loss.detach().item(),
                            "global_inv": g_detail["inv"].item(),
                            "global_var": g_detail["var"].item(),
                            "global_cov": g_detail["cov"].item(),
                            "global_std_x": g_detail["std_x"].item(),
                            "lr": cur_lr,
                            "opt_step_time_sec": opt_step_time,
                            "throughput_samples_per_sec": effective_bs / opt_step_time,
                        }, step=global_step)

                        if is_main_process() and (global_step % log_interval == 0):
                            print(
                                f"[E2E][epoch {epoch+1:03d}/{num_epochs:03d}] "
                                f"[step {step:04d}/{steps_per_epoch:04d}] "
                                f"[global {global_step:07d}] "
                                f"lr={cur_lr:.6f} "
                                f"loss={loss.item():.4f} | "
                                f"G: inv={g_detail['inv']:.8f} "
                                f"var={g_detail['var']:.4f} "
                                f"cov={g_detail['cov']:.4f} "
                                f"std={g_detail['std_x']:.3f}")

                        del z_globals_1, z_globals_2
                        z_globals_1 = []
                        z_globals_2 = []
                        accum_count = 0

            elif args.ssl_method == 'simsiam':
                # =============================================
                # SimSiam end-to-end (accumulate K steps)
                # =============================================
                if accum_count == 0:
                    accum_start = time.time()

                with torch.amp.autocast(device_type=device.type,
                                        enabled=(device.type=="cuda")):
                    out1, out2 = model(x1, x2)

                z_globals_1.append(out1["z_global"])
                z_globals_2.append(out2["z_global"])
                accum_count += 1

                if accum_count == K:
                    with torch.amp.autocast(device_type=device.type,
                                            enabled=(device.type=="cuda")):
                        all_z1 = torch.cat(z_globals_1, dim=0)
                        all_z2 = torch.cat(z_globals_2, dim=0)
                        p1 = simsiam_predictor(all_z1)
                        p2 = simsiam_predictor(all_z2)
                        ss_detail = loss_fn(p1, all_z1, p2, all_z2,
                                            return_details=True)
                        loss = ss_detail["loss"]

                    scaler.scale(loss).backward()

                    cur_lr = adjust_learning_rate(
                        optimizer, global_step, base_lr,
                        warmup_epochs, num_epochs, opt_steps_per_epoch)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    opt_step_time = time.time() - accum_start
                    wandb.log({
                        "phase": 0,
                        "loss": loss.detach().item(),
                        "cos_sim": ss_detail["cos_sim"].item(),
                        "z_std": ss_detail["z_std"].item(),
                        "lr": cur_lr,
                        "opt_step_time_sec": opt_step_time,
                        "throughput_samples_per_sec": effective_bs / opt_step_time,
                    }, step=global_step)

                    if is_main_process() and (global_step % log_interval == 0):
                        print(
                            f"[SimSiam][epoch {epoch+1:03d}/{num_epochs:03d}] "
                            f"[step {step:04d}/{steps_per_epoch:04d}] "
                            f"[global {global_step:07d}] "
                            f"lr={cur_lr:.6f} "
                            f"loss={loss.item():.4f} | "
                            f"cos_sim={ss_detail['cos_sim']:.4f} "
                            f"z_std={ss_detail['z_std']:.4f}")

                    del z_globals_1, z_globals_2
                    z_globals_1 = []
                    z_globals_2 = []
                    accum_count = 0

            elif args.ssl_method == 'moco':
                # =============================================
                # MoCo v2 end-to-end (accumulate K steps)
                # =============================================
                if accum_count == 0:
                    accum_start = time.time()

                # online encoder forward
                with torch.amp.autocast(device_type=device.type,
                                        enabled=(device.type=="cuda")):
                    out1 = model.forward_one(x1)

                # momentum encoder forward (no grad)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type,
                                            enabled=(device.type=="cuda")):
                        out2_m = moco_encoder(x2)  # uses CLHybridViT.__call__ ??forward(x2, None)
                        # out2_m is a dict on first positional arg only
                        if isinstance(out2_m, dict):
                            k_embed = out2_m["z_global"]
                        else:
                            k_embed = out2_m

                z_globals_1.append(out1["z_global"])    # queries
                z_globals_2.append(k_embed)              # keys (no grad)
                accum_count += 1

                if accum_count == K:
                    with torch.amp.autocast(device_type=device.type,
                                            enabled=(device.type=="cuda")):
                        all_q = torch.cat(z_globals_1, dim=0)
                        all_k = torch.cat(z_globals_2, dim=0)
                        mc_detail = loss_fn(all_q, all_k,
                                            return_details=True)
                        loss = mc_detail["loss"]

                    scaler.scale(loss).backward()

                    cur_lr = adjust_learning_rate(
                        optimizer, global_step, base_lr,
                        warmup_epochs, num_epochs, opt_steps_per_epoch)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                    # EMA update momentum encoder
                    moco_encoder.update(model)

                    global_step += 1
                    opt_step_time = time.time() - accum_start
                    wandb.log({
                        "phase": 0,
                        "loss": loss.detach().item(),
                        "pos_sim": mc_detail["pos_sim"],
                        "neg_sim": mc_detail["neg_sim"],
                        "moco_acc": mc_detail["acc"].item(),
                        "lr": cur_lr,
                        "opt_step_time_sec": opt_step_time,
                        "throughput_samples_per_sec": effective_bs / opt_step_time,
                    }, step=global_step)

                    if is_main_process() and (global_step % log_interval == 0):
                        print(
                            f"[MoCo][epoch {epoch+1:03d}/{num_epochs:03d}] "
                            f"[step {step:04d}/{steps_per_epoch:04d}] "
                            f"[global {global_step:07d}] "
                            f"lr={cur_lr:.6f} "
                            f"loss={loss.item():.4f} | "
                            f"pos={mc_detail['pos_sim']:.4f} "
                            f"neg={mc_detail['neg_sim']:.4f} "
                            f"acc={mc_detail['acc']:.4f}")

                    del z_globals_1, z_globals_2
                    z_globals_1 = []
                    z_globals_2 = []
                    accum_count = 0



        # --- handle leftover mini-batches at end of epoch ---
        if accum_count > 0:
            if args.two_steps:
                # two_steps: may have pending local-only grads and/or pending global grads
                if phase in (2, 3) and len(z_globals_1) > 0:
                    with torch.amp.autocast(device_type=device.type,
                                            enabled=(device.type=="cuda")):
                        all_z1 = torch.cat(z_globals_1, dim=0)
                        all_z2 = torch.cat(z_globals_2, dim=0)
                        global_loss = loss_fn(all_z1, all_z2)
                    scaler.scale(global_loss).backward()
                scaler.step(optimizer)
                scaler.update()
                global_step += 1
                del z_globals_1, z_globals_2
                z_globals_1 = []
                z_globals_2 = []
                total_local_loss = 0.0
                accum_count = 0
                optimizer.zero_grad(set_to_none=True)
            else:
                # end-to-end (VICReg / SimSiam / MoCo): flush remaining accumulated embeddings (<K mini-batches)
                cur_effective_bs = args.batch_size * accum_count
                with torch.amp.autocast(device_type=device.type,
                                        enabled=(device.type=="cuda")):
                    all_z1 = torch.cat(z_globals_1, dim=0)
                    all_z2 = torch.cat(z_globals_2, dim=0)
                    if args.ssl_method == 'vicreg':
                        loss = loss_fn(all_z1, all_z2)
                    elif args.ssl_method == 'simsiam':
                        p1 = simsiam_predictor(all_z1)
                        p2 = simsiam_predictor(all_z2)
                        loss = loss_fn(p1, all_z1, p2, all_z2)
                    elif args.ssl_method == 'moco':
                        loss = loss_fn(all_z1, all_z2)
                scaler.scale(loss).backward()
                cur_lr = adjust_learning_rate(
                    optimizer, global_step, base_lr,
                    warmup_epochs, num_epochs, opt_steps_per_epoch)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if args.ssl_method == 'moco':
                    moco_encoder.update(model)
                global_step += 1
                opt_step_time = time.time() - accum_start
                wandb.log({
                    "phase": 0,
                    "loss": loss.detach().item(),
                    "lr": cur_lr,
                    "opt_step_time_sec": opt_step_time,
                    "throughput_samples_per_sec": cur_effective_bs / opt_step_time,
                }, step=global_step)
                del z_globals_1, z_globals_2
                z_globals_1 = []
                z_globals_2 = []
                accum_count = 0

        # --- KNN evaluation ---
        if (args.knn_eval_interval > 0
                and (epoch + 1) % args.knn_eval_interval == 0):
            knn_acc = knn_evaluate(model, knn_train_loader, knn_val_loader,
                                  device, k=5)
            print(f"  ??KNN eval (epoch {epoch+1}): acc={knn_acc:.4f}")
            wandb.log({"knn_acc": knn_acc}, step=global_step)
            model.train()

        # --- epoch timing ---
        epoch_time = time.time() - epoch_start
        phase_times[phase] += epoch_time
        elapsed_total = time.time() - total_train_start
        epoch_throughput = epoch_samples / epoch_time if epoch_time > 0 else 0

        if device.type == "cuda":
            gpu_peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
            gpu_current_mem = torch.cuda.memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        else:
            gpu_peak_mem = 0.0
            gpu_current_mem = 0.0

        wandb.log({
            "epoch": epoch + 1,
            "epoch_time_sec": epoch_time,
            "elapsed_total_sec": elapsed_total,
            "epoch_throughput_samples_per_sec": epoch_throughput,
            "gpu_peak_mem_gb": gpu_peak_mem,
            "gpu_current_mem_gb": gpu_current_mem,
        }, step=global_step)

        if args.two_steps:
            wandb.log({
                "phase1_cumul_time_sec": phase_times[1],
                "phase2_cumul_time_sec": phase_times[2],
                "phase3_cumul_time_sec": phase_times[3],
            }, step=global_step)

        if is_main_process():
            if args.two_steps:
                print(f"  ??Epoch {epoch+1} time: {epoch_time:.1f}s | "
                      f"Total: {elapsed_total:.1f}s | "
                      f"Phase{phase} cumul: {phase_times[phase]:.1f}s | "
                      f"GPU peak: {gpu_peak_mem:.2f}GB")
            else:
                print(f"  ??Epoch {epoch+1} time: {epoch_time:.1f}s | "
                      f"Total: {elapsed_total:.1f}s | "
                      f"GPU peak: {gpu_peak_mem:.2f}GB")

        # --- Ctrl+C graceful exit ---
        if _stop_requested:
            save_checkpoint(f"interrupted_epoch{epoch+1}", epoch + 1)
            print(f"Training interrupted at epoch {epoch+1}. Exiting.")
            break

    else:
        # normal completion (loop didn't break)
        save_checkpoint("pretrained", num_epochs)
        print("Training complete.")

    # --- Final timing summary ---
    total_time = time.time() - total_train_start
    print(f"\n{'='*60}")
    print(f"  Total training time: {total_time:.1f}s ({total_time/3600:.2f}h)")
    if args.two_steps:
        print(f"  Phase 1 (local) time:        {phase_times[1]:.1f}s ({phase_times[1]/3600:.2f}h)")
        print(f"  Phase 2 (local+global) time: {phase_times[2]:.1f}s ({phase_times[2]/3600:.2f}h)")
        print(f"  Phase 3 (global) time:       {phase_times[3]:.1f}s ({phase_times[3]/3600:.2f}h)")
    print(f"{'='*60}")

    final_log = {
        "total_train_time_sec": total_time,
        "total_train_time_hours": total_time / 3600,
    }
    if args.two_steps:
        final_log.update({
            "phase1_total_time_sec": phase_times[1],
            "phase2_total_time_sec": phase_times[2],
            "phase3_total_time_sec": phase_times[3],
        })
    wandb.log(final_log)
    wandb.finish()
