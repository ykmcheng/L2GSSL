import argparse
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from mst.models.vicreg_model import VICRegLoss, adjust_learning_rate, knn_eval
from train_utils import configure_cuda_runtime, get_dataset, is_main_process, seed_everything, setup_ddp
from train_utils.ssl import (
    build_fraction_masks,
    build_ssl_method_components,
    build_ssl_optimizer,
    build_ssl_pretrainer,
    build_ssl_view_dataset,
    resolve_vicreg_phase,
    wrap_ssl_ddp,
)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['DUKE', 'LIDC', 'MRNet'])
    parser.add_argument('--model', type=str, required=True, choices=['ResNet', 'ResNetSliceTrans', 'DinoV2ClassifierSlice'])
    parser.add_argument('--path_root_output', type=str, default='./runs', help="Root output path")
    parser.add_argument('--batch_size', type=int, default=2, help="Batch size per GPU/CPU for pretraining")
    parser.add_argument('--num_epochs', type=int, default=100, help="Number of epochs for pretraining")
    parser.add_argument('--seed', type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument('--drop_path_rate', type=float, default=0.0, help="Stochastic depth rate")
    parser.add_argument('--dinov2_pretrained', action='store_true',
                        help="Initialize the DinoV2 encoder from official DINOv2 pretrained weights. Default: random init.")
    parser.add_argument('--workers', type=int, default=4, help="Number of dataloader workers")
    parser.add_argument('--fold', type=int, default=0, help="Dataset fold for strict inductive SSL pretraining/evaluation")
    parser.add_argument('--data_root', type=str, default='/work/ykmchen1003/LIDC-IDRI/',
                        help="Dataset root override. Currently used for LIDC pretraining paths.")
    parser.add_argument('--ssl_method', type=str, default='vicreg', choices=['vicreg', 'moco', 'simsiam'])
    parser.add_argument('--proj_dim', type=int, default=2048, help="Projector output dim")
    parser.add_argument('--projector_layers', type=int, default=3, help="Number of projector layers")
    parser.add_argument('--moco_queue_size', type=int, default=4096, help="MoCo queue size")
    parser.add_argument('--moco_temperature', type=float, default=0.2, help="MoCo temperature")
    parser.add_argument('--moco_momentum', type=float, default=0.999, help="MoCo EMA momentum")
    parser.add_argument('--two_steps', action='store_true', help="Use two steps 3-phase training")
    parser.add_argument('--accum_steps', type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument('--phase1_epochs', type=int, default=30, help="Phase 1 duration: local-only training")
    parser.add_argument('--phase2_epochs', type=int, default=40, help="Phase 2 duration: local+global training")
    parser.add_argument('--var_coeff', type=float, default=25.0, help="VICReg variance coefficient")
    parser.add_argument('--norm', type=str, default='bn', choices=['ln', 'bn'], help="Projector normalization (ln or bn)")
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help="Directory to save checkpoints")
    parser.add_argument('--local_fraction', type=float, default=1.0,
                        help="Fraction of batches to use for local (slice-level) loss [0.0, 1.0]. Only for vicreg two_steps.")
    parser.add_argument('--global_fraction', type=float, default=1.0,
                        help="Fraction of batches to use for global (volume-level) loss [0.0, 1.0]. Only for vicreg two_steps.")
    parser.add_argument('--no_detach_global', '--no-detach-global', dest='detach_global', action='store_false', default=True,
                        help="Allow global loss gradients to flow back into the shared slice encoder. Only for vicreg two_steps. Default: global is detached.")
    parser.add_argument('--skip_knn', action='store_true', help="Skip KNN evaluation during pretraining")
    args = parser.parse_args()

    # DDP/runtime setup
    configure_cuda_runtime(cuda_alloc_conf="expandable_segments:True,max_split_size_mb:64", matmul_precision="high")
    runtime = setup_ddp()
    is_ddp = runtime.is_ddp
    local_rank = runtime.local_rank
    seed_everything(args.seed)
    device = runtime.device
    configure_cuda_runtime(h100_safe_math=True)

    #------------ Settings/Defaults ----------------
    # Checkpoint directory
    ckpt_dir = Path(args.checkpoint_dir)
    # Build a descriptive name for this run's checkpoints
    ckpt_name_parts = [args.ssl_method]
    if args.two_steps and args.ssl_method == 'vicreg':
        ckpt_name_parts.append('twosteps')
    if args.var_coeff != 25.0 and args.ssl_method == 'vicreg':
        ckpt_name_parts.append(f'coe{int(args.var_coeff)}')
    ckpt_name_parts.append(f'fold{args.fold}')
    ckpt_basename = '_'.join(ckpt_name_parts)  # e.g. "vicreg_twosteps" or "moco"

    # Incorporate fraction info into checkpoint name for traceability
    if args.local_fraction < 1.0 or args.global_fraction < 1.0:
        ckpt_name_parts.append(f'L{int(args.local_fraction*100):03d}_G{int(args.global_fraction*100):03d}')
    if args.two_steps and args.ssl_method == 'vicreg' and not args.detach_global:
        ckpt_name_parts.append("no_detach_global")
    ckpt_basename = '_'.join(ckpt_name_parts)

    if is_main_process():
        print(f"\n" + "="*50)
        print(f"  Starting MST Training: {ckpt_basename.upper()}")
        print(f"  Dataset: {args.dataset} | Model: {args.model}")
        print(f"  DINOv2 pretrained weights: {args.dinov2_pretrained}")
        print(f"  Fold: {args.fold} (pretrain uses train+val only; test excluded)")
        if args.local_fraction < 1.0 or args.global_fraction < 1.0:
            print(f"  Local Fraction: {args.local_fraction:.0%} | Global Fraction: {args.global_fraction:.0%}")
        if args.two_steps and args.ssl_method == 'vicreg':
            print(f"  Detach Global: {args.detach_global}")
        print(f"  Checkpoints will be saved to: {ckpt_dir / f'pretrain_{ckpt_basename}.pth'}")
        print("="*50 + "\n")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
    # ------------ Load Pretrain Data ----------------
    dataset_kwargs = {}
    if args.dataset == 'LIDC':
        dataset_kwargs['path_root'] = args.data_root
    ds_train = get_dataset(args.dataset, fold=args.fold, split='pretrain',
    transform=None,             
    image_resize=None,
    resample=None,
    restrict_z=False,
    to_tensor=False,     # ? Subject嚗??Ｗ?頧?tensor
    **dataset_kwargs,
    )

    # ------------ SSL View Augmentation ----------------
    train_ssl = build_ssl_view_dataset(ds_train)
    sampler = DistributedSampler(train_ssl, shuffle=True) if is_ddp else None
    loader = DataLoader(train_ssl, batch_size=args.batch_size, shuffle=(sampler is None),
                    sampler=sampler, num_workers=args.workers, pin_memory=(device.type=="cuda"), 
                    persistent_workers=(args.workers > 0), drop_last=True)
    
    # ------------KNN Accuracy Data Load--------------
    if not args.skip_knn:
        knn_workers = min(2, args.workers)  # kNN runs infrequently; avoid CPU oversubscription
        dataset_kwargs = {}
        if args.dataset == 'LIDC':
            dataset_kwargs['path_root'] = args.data_root
        ds_bank = get_dataset(args.dataset, fold=args.fold, split='train',
        transform=None, image_resize=None, resample=None, restrict_z=True, to_tensor=True,
        **dataset_kwargs)

        ds_query = get_dataset(args.dataset, fold=args.fold, split='val',
            transform=None, image_resize=None, resample=None, restrict_z=True, to_tensor=True,
            **dataset_kwargs)

        loader_bank  = DataLoader(ds_bank,  batch_size=4, shuffle=False, num_workers=knn_workers, pin_memory=(device.type=="cuda"))
        loader_query = DataLoader(ds_query, batch_size=4, shuffle=False, num_workers=knn_workers, pin_memory=(device.type=="cuda"))

    # ------------ Model & Optimizer ----------------
    model = build_ssl_pretrainer(args, device)
    simsiam_predictor, simsiam_loss_fn, moco_encoder, moco_loss_fn = build_ssl_method_components(args, model, device)
    model, simsiam_predictor = wrap_ssl_ddp(model, simsiam_predictor, is_ddp=is_ddp, local_rank=local_rank)

    # ------------ Accumulation config ----------------
    K = args.accum_steps
    effective_bs = args.batch_size * K
    print(f"Gradient accumulation: K={K}, mini_bs={args.batch_size}, effective_bs={effective_bs}")

    optimizer, base_lr = build_ssl_optimizer(args, model, simsiam_predictor, effective_bs)

    num_epochs = args.num_epochs
    warmup_epochs = 20 # Increased warmup for stability
    steps_per_epoch = len(loader)
    opt_steps_per_epoch = steps_per_epoch // K if K > 1 else steps_per_epoch
    log_interval = max(1, opt_steps_per_epoch // 5)
    global_step = 0

    # Loss function for VICReg (used in phase training)
    vicreg_loss_fn = VICRegLoss(var_coeff=args.var_coeff).to(device)


    # ------------ Phase boundaries ----------------
    phase1_end = args.phase1_epochs                       # local only
    phase2_end = args.phase1_epochs + args.phase2_epochs  # local + global
    print(f"Training schedule: "
          f"Phase1 (local) epoch 1-{phase1_end} | "
          f"Phase2 (local+global) epoch {phase1_end+1}-{phase2_end} | "
          f"Phase3 (global) epoch {phase2_end+1}-{num_epochs}")

    # ------------ Training Loop ----------------
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)

        model.train()
        
        # --- determine current phase ---
        phase = resolve_vicreg_phase(args, epoch)
        if args.two_steps and args.ssl_method == 'vicreg':
            if is_main_process() and (epoch == 0 or epoch == phase1_end or epoch == phase2_end):
                print(f">>> Entering Phase {phase} at epoch {epoch+1}")

        # --- accumulators ---
        z_globals_1 = []
        z_globals_2 = []
        total_local_loss = 0.0
        total_simsiam_loss = 0.0
        last_simsiam_detail = None
        accum_count = 0
        optimizer.zero_grad(set_to_none=True)

        # Pre-compute deterministic masks for local/global fraction ablation.
        _local_mask, _global_mask = build_fraction_masks(args, epoch, len(loader))
        _use_fraction_mask = _local_mask is not None

        for step, batch in enumerate(loader, 1):
            if _use_fraction_mask:
                do_local  = _local_mask[step - 1]
                do_global = _global_mask[step - 1]
            else:
                do_local  = True
                do_global = True
            
            x1 = batch['view1'].to(device, non_blocking=True)
            x2 = batch['view2'].to(device, non_blocking=True)
            
            # =============================================
            # VICReg with two_steps (3-phase training)
            # =============================================
            if args.ssl_method == 'vicreg' and args.two_steps:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                    out1 = model.module.forward_one(x1) if is_ddp else model.forward_one(x1)
                    out2 = model.module.forward_one(x2) if is_ddp else model.forward_one(x2)

                if phase == 1:
                    if do_local:
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                            local_loss = vicreg_loss_fn(out1["z_local"], out2["z_local"]) / K
                        local_loss.backward()
                        total_local_loss += local_loss.detach()
                    accum_count += 1
                    if accum_count == K:
                        cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                        optimizer.step()
                        global_step += 1
                        if is_main_process() and (global_step % log_interval == 0):
                            l_val = total_local_loss.item() if isinstance(total_local_loss, torch.Tensor) else total_local_loss
                            print(f"[P1][epoch {epoch+1:03d}] step {step:05d}/{steps_per_epoch:05d} lr={cur_lr:.6f} local_loss={l_val:.4f}")
                        total_local_loss = 0.0; accum_count = 0
                        optimizer.zero_grad(set_to_none=True)

                elif phase == 2:
                    if do_local:
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                            local_loss = vicreg_loss_fn(out1["z_local"], out2["z_local"]) / K
                        retain_local_graph = do_global and (not args.detach_global)
                        local_loss.backward(retain_graph=retain_local_graph)
                        total_local_loss += local_loss.detach()
                    if do_global:
                        z_globals_1.append(out1["z_global"])
                        z_globals_2.append(out2["z_global"])
                    accum_count += 1
                    if accum_count == K:
                        if len(z_globals_1) > 0:
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                                all_z1 = torch.cat(z_globals_1, dim=0)
                                all_z2 = torch.cat(z_globals_2, dim=0)
                                global_loss = vicreg_loss_fn(all_z1, all_z2)
                            del z_globals_1, z_globals_2
                            z_globals_1, z_globals_2 = [], []
                            global_loss.backward()
                        else:
                            global_loss = torch.tensor(0.0)
                        cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                        optimizer.step()
                        global_step += 1
                        if is_main_process() and (global_step % log_interval == 0):
                            l_val = total_local_loss.item() if isinstance(total_local_loss, torch.Tensor) else total_local_loss
                            g_val = global_loss.item() if isinstance(global_loss, torch.Tensor) else global_loss
                            tl = l_val + g_val
                            print(f"[P2][epoch {epoch+1:03d}] step {step:05d}/{steps_per_epoch:05d} lr={cur_lr:.6f} loss={tl:.4f} (L={l_val:.4f}, G={g_val:.4f})")
                        total_local_loss = 0.0; accum_count = 0
                        optimizer.zero_grad(set_to_none=True)

                elif phase == 3:
                    if do_global:
                        z_g1 = out1["z_global"]; z_g2 = out2["z_global"]
                        z_globals_1.append(z_g1); z_globals_2.append(z_g2)
                    del out1, out2
                    accum_count += 1
                    if accum_count == K:
                        if len(z_globals_1) > 0:
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                                all_z1 = torch.cat(z_globals_1, dim=0)
                                all_z2 = torch.cat(z_globals_2, dim=0)
                                global_loss = vicreg_loss_fn(all_z1, all_z2)
                            del z_globals_1, z_globals_2
                            z_globals_1, z_globals_2 = [], []
                            global_loss.backward()
                        cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                        optimizer.step()
                        global_step += 1
                        if is_main_process() and (global_step % log_interval == 0):
                            gl_val = global_loss.item() if isinstance(global_loss, torch.Tensor) else 0.0
                            print(f"[P3][epoch {epoch+1:03d}] step {step:05d}/{steps_per_epoch:05d} lr={cur_lr:.6f} global_loss={gl_val:.4f}")
                        accum_count = 0
                        optimizer.zero_grad(set_to_none=True)

            # =============================================
            # VICReg end-to-end (no two_steps)
            # =============================================
            elif args.ssl_method == 'vicreg' and not args.two_steps:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                    out1 = model.module.forward_one(x1) if is_ddp else model.forward_one(x1)
                    out2 = model.module.forward_one(x2) if is_ddp else model.forward_one(x2)
                z_globals_1.append(out1["z_global"])
                z_globals_2.append(out2["z_global"])
                accum_count += 1
                if accum_count == K:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                        all_z1 = torch.cat(z_globals_1, dim=0)
                        all_z2 = torch.cat(z_globals_2, dim=0)
                        loss = vicreg_loss_fn(all_z1, all_z2)
                    del z_globals_1, z_globals_2
                    z_globals_1, z_globals_2 = [], []
                    loss.backward()
                    cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if is_main_process() and (global_step % log_interval == 0):
                        print(f"[VICReg][epoch {epoch+1:03d}] step {step:05d}/{steps_per_epoch:05d} lr={cur_lr:.6f} loss={loss.item():.4f}")
                    accum_count = 0

            # =============================================
            # SimSiam (end-to-end, accumulate K steps)
            # =============================================
            elif args.ssl_method == 'simsiam':
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                    out1 = model.module.forward_one(x1) if is_ddp else model.forward_one(x1)
                    out2 = model.module.forward_one(x2) if is_ddp else model.forward_one(x2)
                z_globals_1.append(out1["z_global"])
                z_globals_2.append(out2["z_global"])
                accum_count += 1
                if accum_count == K:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                        all_z1 = torch.cat(z_globals_1, dim=0)
                        all_z2 = torch.cat(z_globals_2, dim=0)
                        p1 = simsiam_predictor(all_z1)
                        p2 = simsiam_predictor(all_z2)
                        ss_detail = simsiam_loss_fn(p1, all_z1, p2, all_z2, return_details=True)
                        loss = ss_detail["loss"]
                    del z_globals_1, z_globals_2
                    z_globals_1, z_globals_2 = [], []
                    loss.backward()
                    cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                    # Keep predictor learning rate constant
                    optimizer.param_groups[2]["lr"] = base_lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if is_main_process() and (global_step % log_interval == 0):
                        print(f"[SimSiam][epoch {epoch+1:03d}] step {step:05d}/{steps_per_epoch:05d} "
                              f"lr={cur_lr:.6f} loss={loss.item():.4f} "
                              f"cos_sim={ss_detail['cos_sim']:.4f} z_std={ss_detail['z_std']:.4f}")
                    accum_count = 0

            # =============================================
            # MoCo v2 (end-to-end, accumulate K steps)
            # =============================================
            elif args.ssl_method == 'moco':
                # Online encoder forward
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                    out1 = model.module.forward_one(x1) if is_ddp else model.forward_one(x1)
                # Momentum encoder forward (no grad)
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                        out2_m = moco_encoder.encoder.forward_one(x2)
                        k_embed = out2_m["z_global"]
                z_globals_1.append(out1["z_global"])   # queries
                z_globals_2.append(k_embed)             # keys (no grad)
                accum_count += 1
                if accum_count == K:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                        all_q = torch.cat(z_globals_1, dim=0)
                        all_k = torch.cat(z_globals_2, dim=0)
                        mc_detail = moco_loss_fn(all_q, all_k, return_details=True)
                        loss = mc_detail["loss"]
                    del z_globals_1, z_globals_2
                    z_globals_1, z_globals_2 = [], []
                    loss.backward()
                    cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    # EMA update momentum encoder
                    moco_encoder.update(model.module if is_ddp else model)
                    global_step += 1
                    if is_main_process() and (global_step % log_interval == 0):
                        print(f"[MoCo][epoch {epoch+1:03d}] step {step:05d}/{steps_per_epoch:05d} "
                              f"lr={cur_lr:.6f} loss={loss.item():.4f} "
                              f"pos={mc_detail['pos_sim']:.4f} neg={mc_detail['neg_sim']:.4f} acc={mc_detail['acc']:.4f}")
                    accum_count = 0

        # Handle leftover accumulations at epoch end
        if accum_count > 0:
            if args.ssl_method == 'vicreg' and args.two_steps and phase in (2, 3) and len(z_globals_1) > 0:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                    all_z1 = torch.cat(z_globals_1, dim=0)
                    all_z2 = torch.cat(z_globals_2, dim=0)
                    global_loss = vicreg_loss_fn(all_z1, all_z2)
                del z_globals_1, z_globals_2
                z_globals_1, z_globals_2 = [], []
                global_loss.backward()
                optimizer.step()
                global_step += 1
                total_local_loss = 0.0; accum_count = 0
                optimizer.zero_grad(set_to_none=True)

            elif args.ssl_method == 'vicreg' and args.two_steps and phase == 1:
                optimizer.step()
                global_step += 1
                total_local_loss = 0.0; accum_count = 0
                optimizer.zero_grad(set_to_none=True)

            elif args.ssl_method in ('vicreg', 'simsiam', 'moco') and len(z_globals_1) > 0:
                # Flush remaining accumulated embeddings for end-to-end methods
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type=="cuda")):
                    all_z1 = torch.cat(z_globals_1, dim=0)
                    all_z2 = torch.cat(z_globals_2, dim=0)
                    if args.ssl_method == 'vicreg':
                        loss = vicreg_loss_fn(all_z1, all_z2)
                    elif args.ssl_method == 'simsiam':
                        p1 = simsiam_predictor(all_z1); p2 = simsiam_predictor(all_z2)
                        loss = simsiam_loss_fn(p1, all_z1, p2, all_z2)
                    elif args.ssl_method == 'moco':
                        loss = moco_loss_fn(all_z1, all_z2)
                del z_globals_1, z_globals_2
                z_globals_1, z_globals_2 = [], []
                loss.backward()
                cur_lr = adjust_learning_rate(optimizer, global_step, base_lr, warmup_epochs, num_epochs, opt_steps_per_epoch)
                if args.ssl_method == 'simsiam':
                    optimizer.param_groups[2]["lr"] = base_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if args.ssl_method == 'moco':
                    moco_encoder.update(model.module if is_ddp else model)
                global_step += 1
                accum_count = 0


        # -------- 瘥?epoch 敺脰? kNN 敹恍?隡?--------

        if is_main_process():
            epoch_time = time.time() - epoch_start_time
            if device.type == 'cuda':
                peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2
                peak_str = f" | GPU Peak: {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB)"
            else:
                peak_str = ""
            if args.two_steps and args.ssl_method == 'vicreg':
                print(f"[epoch {epoch+1:03d}] Phase {phase} completed in {epoch_time:.2f}s{peak_str}")
            else:
                print(f"[epoch {epoch+1:03d}] [{args.ssl_method.upper()}] Epoch completed in {epoch_time:.2f}s{peak_str}")
                
        if not args.skip_knn and ((epoch + 1) % 20 == 0):
            if is_ddp:
                dist.barrier()  # Synchronize all processes before kNN to prevent other cards from proceeding
            if is_main_process():
                print(f"[epoch {epoch+1:03d}] Running kNN Evaluation...")
                eval_model = model.module if is_ddp else model
                top1 = knn_eval(eval_model, loader_bank, loader_query, k=20, T=0.07, device=str(device))
                print(f"[epoch {epoch+1:03d}] kNN@top1 = {top1*100:.2f}%")
            if is_ddp:
                dist.barrier()  # Synchronize all processes after kNN to ensure everyone starts the next epoch together


    # ------------ Save Final Model ----------------
    if is_ddp:
        dist.barrier()

    if is_main_process():
        save_model = model.module if is_ddp else model
        backbone_sd = save_model.backbone.state_dict()

        # Save to checkpoints directory
        final_ckpt_backbone = ckpt_dir / f'pretrain_{ckpt_basename}.pth'
        torch.save(backbone_sd, final_ckpt_backbone)
        print(f"saved backbone to checkpoints: {final_ckpt_backbone}")


    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()