"""
Small SSL pretraining builders shared by main_pretrain.py.
"""

from __future__ import annotations

import random

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from data.datasets.dataset_aug_for_contrastive import make_post_tensor, view_aug
from data.datasets.dataset_contrastive import CL_Module
from data.datasets.dataset_paired_views import PairedTwoView
from mst.models.moco_model import MomentumEncoder, MoCov2Loss
from mst.models.simsiam_model import SimSiamLoss, SimSiamPredictor
from mst.models.vicreg_model import DinoV2VICRegPretrainer, LARS, exclude_bias_and_norm


def build_ssl_view_dataset(base_dataset):
    intensity1 = view_aug(gamma=True, bias=True, blur=True, affine=True, noise=True)
    intensity2 = view_aug(gamma=True, bias=True, blur=True, affine=True, noise=True)
    paired = PairedTwoView(intensity1, intensity2)
    return CL_Module(
        base_dataset,
        paired_view_maker=paired,
        include_target=False,
        return_none_on_bad=False,
        post=make_post_tensor(norm=None),
    )


def build_ssl_pretrainer(args, device):
    return DinoV2VICRegPretrainer(
        in_ch=3,
        pretrained=args.dinov2_pretrained,
        model_size="s",
        two_steps=(args.two_steps and args.ssl_method == "vicreg"),
        slice_fusion="transformer",
        use_slice_pos_emb=False,
        projector_out_dim=args.proj_dim,
        projector_hidden_dim=args.proj_dim,
        projector_layers=args.projector_layers,
        projector_bn_on_last=(args.ssl_method == "simsiam"),
        norm=args.norm,
        drop_path_rate=args.drop_path_rate,
        local_loss_coeff=1.0,
        global_loss_coeff=1.0,
        detach_global=args.detach_global,
        consistency=False,
        consistency_coeff=0.5,
    ).to(device)


def build_ssl_method_components(args, model, device):
    simsiam_predictor = None
    simsiam_loss_fn = None
    moco_encoder = None
    moco_loss_fn = None

    if args.ssl_method == "simsiam":
        simsiam_predictor = SimSiamPredictor(dim=args.proj_dim, norm=args.norm).to(device)
        simsiam_loss_fn = SimSiamLoss().to(device)
        print(f"Using SimSiam loss (proj_dim={args.proj_dim})")
    elif args.ssl_method == "moco":
        moco_encoder = MomentumEncoder(model, m=args.moco_momentum).to(device)
        moco_loss_fn = MoCov2Loss(
            dim=args.proj_dim,
            queue_size=args.moco_queue_size,
            temperature=args.moco_temperature,
        ).to(device)
        print(f"Using MoCo v2 loss (proj_dim={args.proj_dim}, queue={args.moco_queue_size}, T={args.moco_temperature})")

    return simsiam_predictor, simsiam_loss_fn, moco_encoder, moco_loss_fn


def wrap_ssl_ddp(model, simsiam_predictor, *, is_ddp: bool, local_rank: int):
    if not is_ddp:
        return model, simsiam_predictor
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    if simsiam_predictor is not None:
        simsiam_predictor = torch.nn.SyncBatchNorm.convert_sync_batchnorm(simsiam_predictor)
        simsiam_predictor = DDP(
            simsiam_predictor,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    return model, simsiam_predictor


def build_ssl_optimizer(args, model, simsiam_predictor, effective_bs: int):
    if args.ssl_method == "simsiam":
        base_lr = 0.02 * (effective_bs / 256)
        decay_params = []
        no_decay_params = []
        for _, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 1e-4},
                {"params": no_decay_params, "weight_decay": 0.0},
                {"params": simsiam_predictor.parameters(), "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
        )
        print(f"Using SGD optimizer for SimSiam (lr={base_lr}, wd=1e-4)")
        return optimizer, base_lr

    base_lr = 0.2 * (effective_bs / 256)
    optimizer = LARS(
        model.parameters(),
        lr=base_lr,
        weight_decay=1e-6,
        weight_decay_filter=exclude_bias_and_norm,
        lars_adaptation_filter=exclude_bias_and_norm,
    )
    return optimizer, base_lr


def resolve_vicreg_phase(args, epoch: int) -> int:
    if not (args.two_steps and args.ssl_method == "vicreg"):
        return 0
    phase1_end = args.phase1_epochs
    phase2_end = args.phase1_epochs + args.phase2_epochs
    if epoch < phase1_end:
        return 1
    if epoch < phase2_end:
        return 2
    return 3


def build_fraction_masks(args, epoch: int, num_steps: int):
    use_fraction_mask = args.local_fraction < 1.0 or args.global_fraction < 1.0
    if not use_fraction_mask:
        return None, None
    rng = random.Random(42 + epoch)
    n_local = int(num_steps * args.local_fraction)
    n_global = int(num_steps * args.global_fraction)
    local_mask = [True] * n_local + [False] * (num_steps - n_local)
    global_mask = [True] * n_global + [False] * (num_steps - n_global)
    rng.shuffle(local_mask)
    rng.shuffle(global_mask)
    return local_mask, global_mask
