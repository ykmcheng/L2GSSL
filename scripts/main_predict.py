from pathlib import Path
import argparse
import logging
from tqdm import tqdm
import os 
import math 
import torch 
import numpy as np 
from sklearn.metrics import confusion_matrix, accuracy_score, average_precision_score, roc_auc_score, log_loss
import matplotlib.pyplot as plt 
import seaborn as sns 
import torch.nn.functional as F
import pandas as pd 
from torchvision.utils import save_image
from monai.metrics import compute_average_surface_distance, compute_iou, DiceMetric, compute_dice
from scipy.stats import mannwhitneyu
from matplotlib.cm import get_cmap

from data.datamodules import DataModule
from data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from mst.models.resnet import ResNet, ResNetSliceTrans
from mst.models.dino import DinoV2ClassifierSlice
from mst.utils.roc_curve import plot_roc_curve, cm2acc, cm2x
from mst.models.utils.functions import tensor2image, tensor_cam2image, minmax_norm, one_hot

from train_utils import get_dataset
from einops import rearrange


def _has_seg_gt(batch):
    return ("mask" in batch) or ("mask_0" in batch) or ("mask_1" in batch)

def _normalize_mask(mask, source):
    if mask is None or isinstance(mask, bool):
        return None
    import torch
    m = torch.as_tensor(mask, dtype=torch.bool, device=source.device)
    if m.dim() == 1:
        m = m.unsqueeze(0).expand(source.shape[0], -1)
    return m

def compute_gradcam(model, source, target_class=None):
    """
    Compute GradCAM for DinoV2ClassifierSlice.
    
    Key insight for ViTs: We hook the INPUT to the last encoder block,
    NOT the output. This is because only the CLS token at the output is
    used downstream (for classification), so patch token gradients at the
    output are zero. At the INPUT, gradients flow through the last block's
    attention mechanism to all patch positions.
    """
    device = source.device
    B, C, D, H, W = source.shape
    H_p, W_p = H // 14, W // 14

    if hasattr(model.encoder, "set_grad_checkpointing"):
        model.encoder.set_grad_checkpointing(False)

    activations = []
    gradients = []

    def fwd_pre_hook(module, inp):
        activations.append(inp[0] if isinstance(inp, tuple) else inp)

    def bwd_hook(module, grad_input, grad_output):
        gradients.append(grad_input[0])

    encoder = model.encoder
    if getattr(encoder, 'chunked_blocks', False):
        last_chunk = list(encoder.blocks)[-1]
        last_block = list(last_chunk)[-1]
    else:
        last_block = list(encoder.blocks)[-1]

    h_fwd = last_block.register_forward_pre_hook(fwd_pre_hook)
    h_bwd = last_block.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    pred = model(source, save_attn=False)

    if target_class is None:
        target_class = pred.argmax(dim=1).item()

    pred[0, target_class].backward()

    h_fwd.remove()
    h_bwd.remove()

    if hasattr(encoder, "set_grad_checkpointing"):
        encoder.set_grad_checkpointing(True)

    act = activations[0].detach()
    grad = gradients[0].detach()

    start_idx = 1 + getattr(encoder, 'num_register_tokens', 0)
    act_patches = act[:, start_idx:, :]    # [B*D, HW, C]
    grad_patches = grad[:, start_idx:, :]  # [B*D, HW, C]

    weights = grad_patches.mean(dim=1, keepdim=True)  # [B*D, 1, C]
    cam = (weights * act_patches).sum(dim=-1)          # [B*D, HW]
    cam = torch.relu(cam)

    cam = cam.view(B, D, H_p, W_p)       
    cam = cam.unsqueeze(1)                 

    slice_scores = cam.mean(dim=(3, 4), keepdim=True) 
    slice_scores = slice_scores / (slice_scores.sum(dim=2, keepdim=True) + 1e-8)
    slice_scores = slice_scores * torch.ones_like(source, device=device)

    cam_min = cam.min()
    cam_max = cam.max()
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    cam = F.interpolate(cam, size=(D, H, W), mode='trilinear', align_corners=False)

    return pred, cam, slice_scores


def compute_saliency(model, source, target_class=None, smoothgrad=True, noise_std=0.1, n_samples=15):
    """
    Compute Smooth Vanilla Saliency Map (SmoothGrad).
    This computes the gradient of the target class logit with respect to the raw input pixels.
    Produces extremely high-resolution maps compared to intermediate GradCAM.
    Averages over multiple noisy samples to reduce static noise.
    """
    device = source.device
    
    # Disable grad checkpointing (can sometimes interfere with backward pass)
    if hasattr(model.encoder, "set_grad_checkpointing"):
        model.encoder.set_grad_checkpointing(False)
        
    total_gradients = torch.zeros_like(source)
    samples = n_samples if smoothgrad else 1
    
    # Initial forward pass to determine target class if not provided
    if target_class is None:
        with torch.no_grad():
            pred = model(source, save_attn=False)
            target_class = pred.argmax(dim=1).item()
    
    for i in range(samples):
        # Add noise if SmoothGrad
        if smoothgrad:
            noise = torch.randn_like(source) * noise_std * (source.max() - source.min())
            noisy_source = source + noise
        else:
            noisy_source = source.clone()
            
        # 1. Enable gradients for the raw input image
        noisy_source.requires_grad_(True)
        model.zero_grad()
        
        # Forward pass
        pred = model(noisy_source, save_attn=False)
        
        # Backward pass from the target class logit
        pred[0, target_class].backward()
        
        # 2. Accumulate absolute gradients (magnitude of contribution)
        total_gradients += noisy_source.grad.detach().abs()
        
    # Average gradients
    cam = total_gradients / samples
    
    # 3. Per-slice importance (sum of absolute gradients per slice)
    slice_scores = cam.mean(dim=(3, 4), keepdim=True)  # [B, 1, D, 1, 1]
    slice_scores = slice_scores / (slice_scores.sum(dim=2, keepdim=True) + 1e-8)
    slice_scores = slice_scores * torch.ones_like(source, device=device)
    
    # Normalize CAM to [0, 1]
    cam_min = cam.min()
    cam_max = cam.max()
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
    
    # Re-enable grad checkpointing
    if hasattr(model.encoder, "set_grad_checkpointing"):
        model.encoder.set_grad_checkpointing(True)
        
    return pred, cam, slice_scores


def get_model(name, **kwargs):
    if name == 'ResNet':
        return ResNet
    elif name == 'ResNetSliceTrans':
        return ResNetSliceTrans
    elif name == 'DinoV2ClassifierSlice':
        return DinoV2ClassifierSlice
    else:
        raise ValueError(f"Unknown model: {name}")


def _pred_trans(model, source, src_key_padding_mask, save_attn=False, use_softmax=True):
    # Run model
    if isinstance(model, ResNetSliceTrans) and save_attn:
        pred = model(source, src_key_padding_mask=src_key_padding_mask, save_attn=save_attn)
    else:
        with torch.no_grad():
            pred = model(source, src_key_padding_mask=src_key_padding_mask, save_attn=save_attn)

    if use_softmax: # Necessary to standardize the scale before TTA average 
        pred = torch.softmax(pred, dim=-1)

    if not save_attn:
        return pred, None, None 

    # Spatial attention     
    weight = model.get_attention_maps()  # [B*D, Heads, HW]
    weight = weight.mean(dim=1) # Mean of heads 
    spatial_shape = weight.shape[-2:] if isinstance(model, ResNetSliceTrans) else torch.tensor(source.shape[3:])//14 
    weight = weight.view(1, 1, source.shape[2], *spatial_shape)

    # Slice attention 
    weight_slice = model.get_slice_attention() # [B*D, Heads, 1]
    weight_slice = weight_slice.mean(dim=1) # Mean of heads 
    weight_slice = weight_slice.view(1, 1, -1, 1, 1)*torch.ones_like(source, device=weight.device)
    return pred, weight, weight_slice


def _pred_resnet(model, source, src_key_padding_mask, save_attn=False, use_softmax=True):
    # Run model
    if save_attn: # Grads required 
        pred = model(source, src_key_padding_mask=src_key_padding_mask, save_attn=True)
    else:
        with torch.no_grad():
            pred = model(source, src_key_padding_mask=src_key_padding_mask, save_attn=False)
    
    if use_softmax: # Necessary to standardize the scale before TTA average 
        pred = torch.softmax(pred, dim=-1)
      
    if not save_attn:
        return pred, None, None 

    weight = model.get_attention_maps()

    # Slice attention (dummy)
    weight_slice = torch.ones_like(source, device=weight.device)

    return pred, weight, weight_slice


def run_pred(model, batch, save_attn=False, use_softmax=True, use_tta=False):

    source = batch['source'] if 'source' in batch else batch['img']
    src_key_padding_mask = _normalize_mask(batch.get('src_key_padding_mask', None), source)
    pred_func = None 
    if isinstance(model, ResNetSliceTrans): 
        pred_func = _pred_trans
    elif isinstance(model, ResNet):
        pred_func = _pred_resnet
    elif isinstance(model, DinoV2ClassifierSlice):
        pred_func = _pred_trans

    pred, weight, weight_slice = pred_func(model, source, src_key_padding_mask, save_attn, use_softmax)

    if use_tta:
        for flip_dim in [(2,), (3,), (4,), (2,3), (2,4), (3,4), (2,3,4),]:
            pred_i, weight_i, weight_slice_i = pred_func(model, torch.flip(source, flip_dim), None, save_attn, use_softmax)
            pred = pred + pred_i
            if save_attn:
                weight = weight + torch.flip(weight_i, flip_dim)
                weight_slice = weight_slice + torch.flip(weight_slice_i, flip_dim)

        pred = pred / 8
        if save_attn:
            weight = weight / 8
            weight_slice = weight_slice / 8

    # Interpolate to required size 
    if save_attn:
        weight = F.interpolate(weight, size=source.shape[2:], mode='trilinear')

    return pred, weight, weight_slice 


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', default='./runs', type=str)
    parser.add_argument('--run_folder', default='LIDC/ResNet', type=str)
    parser.add_argument('--output_dir', default='./', type=str)
    parser.add_argument('--get_attention', action='store_true', help='Flag to get attention')
    parser.add_argument('--enhanced_attention', action='store_true', help='Use enhanced attention rollout and smoothing')
    parser.add_argument('--only_correct', action='store_true', help='Only save attention maps for correctly predicted images')
    parser.add_argument('--get_segmentation', action='store_true', help='Flag to get attention')
    parser.add_argument('--use_tta', action='store_true', help='Use test time augmentation')
    parser.add_argument('--use_gradcam', action='store_true', help='Use GradCAM instead of attention for heatmaps')
    parser.add_argument('--max_attention_samples', type=int, default=5, help='Limit number of attention maps to save. Set to -1 to save all.')
    parser.add_argument('--ablation_mode', type=str, default='none', choices=['none', 'mask_tumor', 'mask_slice'], help='Ablation experiment: mask tumor regions or key slices.')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test', 'ssl', 'pretrain'], help='Dataset split to use for prediction/attention')
    parser.add_argument('--shuffle_test_slices', action='store_true', help='Shuffle the slice sequence order of the test/evaluation volumes')
    parser.add_argument('--fold', type=int, default=0, help='Dataset fold for cross-validation splits')
    parser.add_argument('--eval_dataset', type=str, default=None,
                        help='Dataset to evaluate on. Defaults to the dataset inferred from --run_folder.')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Optional dataset root override. For LNDB, point to the LIDC-style LNDb root.')

    args = parser.parse_args()
    get_attention = args.get_attention
    max_attention_samples = args.max_attention_samples
    get_segmentation = args.get_segmentation
    use_tta = args.use_tta
    print(f"Using TTA {use_tta}")

    run_folder = Path(args.run_folder)
    train_dataset = run_folder.parent.name
    dataset = args.eval_dataset if args.eval_dataset is not None else train_dataset
    dataset_key = dataset.upper()
    model_name = run_folder.name.split('_', 1)[0]

    #------------ Settings/Defaults ----------------
    path_run = Path(args.run_dir)/run_folder
    results_folder = 'results_tta' if use_tta else 'results'
    if args.split != 'test':
        results_folder += f'_{args.split}'
    results_folder += f'_fold{args.fold}'
    path_out = Path(args.output_dir)/results_folder/run_folder
    path_out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fontdict = {'fontsize': 10, 'fontweight': 'bold'}
    torch.set_float32_matmul_precision('high')

    # ------------ Logging --------------------
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO) 
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(path_out / f'{Path(__file__).name}.txt', mode='w'))

    # ------------ Load Data ----------------
    if dataset_key == 'LNDB':
        if args.data_root is None:
            raise ValueError('--data_root is required when --eval_dataset LNDB')
        ds_test = LIDC_Dataset3D(path_root=args.data_root, fold=args.fold, split=args.split)
    else:
        dataset_kwargs = {}
        if args.data_root is not None:
            dataset_kwargs['path_root'] = args.data_root
        ds_test = get_dataset(name=dataset, fold=args.fold, split=args.split, **dataset_kwargs)
        
    dm = DataModule(
        ds_test = ds_test,
        batch_size=1, 
        num_workers=16,
        pin_memory=True,
    ) 


    # ------------ Initialize Model ------------
    model = get_model(model_name)
    model = model.load_best_checkpoint(path_run)
    model.to(device)
    model.eval()
    
    # Store flag inside the model so it accesses it intrinsically during hook retrieval
    model.use_enhanced_attention = args.enhanced_attention

    results = []
    results_seg = []
    counter = 0 


    for n, batch in enumerate(tqdm(dm.test_dataloader())):

        source, target = batch['source'], batch['target']
        uid = batch['uid'][0] if isinstance(batch['uid'], list) else str(batch['uid'].item())

        # ==========================================
        # Shuffle Slices Logic for 3D Robustness Check
        # ==========================================
        if args.shuffle_test_slices:
            g = torch.Generator()
            g.manual_seed(n + 12345)
            perm = torch.randperm(source.shape[2], generator=g)
            source = source[:, :, perm]
            batch['source'] = source
            if 'src_key_padding_mask' in batch and batch['src_key_padding_mask'] is not None:
                batch['src_key_padding_mask'] = batch['src_key_padding_mask'][:, perm]
            if 'mask' in batch and batch['mask'] is not None:
                batch['mask'] = batch['mask'][:, :, perm]

        # ==========================================
        # Ablation Logic (Mask Key-slice / Tumor)
        # ==========================================
        if args.ablation_mode != 'none' and 'mask' in batch:
            mask = batch['mask']
            # Assumption: minimum pixel value reflects the padded bounds. 
            # Often it is -1.0 depending on data scaling: (-1, 1). We'll compute min for safety.
            pad_val = source.min().item()
            
            if args.ablation_mode == 'mask_tumor':
                source[mask > 0] = pad_val
            elif args.ablation_mode == 'mask_slice':
                # mask shape is [B, 1, D, H, W]
                # has_tumor_slices: [B, 1, D]
                has_tumor_slices = mask.sum(dim=(3, 4)) > 0
                # expand to match [B, 1, D, H, W]
                has_tumor_slices = has_tumor_slices.unsqueeze(-1).unsqueeze(-1).expand_as(source)
                source[has_tumor_slices] = pad_val
            
            # Write back the modified source to batch for downstream compatibility
            batch['source'] = source
  
        if get_segmentation:
            pred, weight, weight_slice = run_pred(
                model, batch, save_attn=True, use_softmax=use_tta, use_tta=use_tta
            )

            if _has_seg_gt(batch):
            # Transfer weights to binary segmentation mask   
                weight = weight.detach().cpu()
                seg = (weight>np.quantile(weight, 0.999)).type(torch.int16)
                seg_hot = one_hot(seg[:, 0], 2)

                seg_gt = batch['mask']
                seg_hot_gt = one_hot(batch['mask'][:,0])
                spacing = batch['affine'][0].diag()[:3]
                vol = math.prod(spacing)

                dice = compute_dice(y_pred=seg_hot, y=seg_gt, include_background=True)
                iou = compute_iou(y_pred=seg_hot, y=seg_hot_gt, include_background=True)
                assd = compute_average_surface_distance(y_pred=seg_hot, y=seg_hot_gt, 
                        include_background=True, symmetric=True, spacing=spacing.tolist())


                results_seg.append({
                    'UID': uid,
                    'Path': batch['path'][0],
                    'Voxel':seg_gt.sum().item(),
                    'Volume': (seg_gt.sum()*vol).item(),
                    'Dice':dice.mean().item(),
                    'IOU':iou.mean().item(),
                    'ASSD': assd.mean().item(),
                    'Dice_foreground':dice[0, 1].item(),
                    'IOU_foreground':iou[0, 1].item(),
                    'ASSD_foreground': assd[0, 1].item(),
                })

        elif get_attention:
            # Output folder  
            subfolder = 'gradcam' if args.use_gradcam else 'attention'
            path_out_dir = path_out/subfolder
            path_out_dir.mkdir(parents=True, exist_ok=True)

            # Skip benign samples (match ori_MST: only plot for malignant)
            if target is not None and target.item() != 1:
                continue

            # Run prediction: Saliency Map or Attention
            if args.use_gradcam and isinstance(model, DinoV2ClassifierSlice):
                # Using pixel-level Saliency Map (SmoothGrad)
                pred, weight, weight_slice = compute_saliency(model, source.to(device), smoothgrad=True, n_samples=15)
                pred = torch.softmax(pred, dim=-1)
            else:
                pred, weight, weight_slice = run_pred(
                    model, batch, save_attn=True, use_softmax=use_tta, use_tta=use_tta
                )

            # --- Filter for only correct predictions ---
            if args.only_correct and target is not None:
                pred_binary = torch.argmax(pred, dim=1)
                if pred_binary[0].item() != target[0].item():
                    continue

            # Only eval limited number
            counter += 1
            if max_attention_samples > 0 and counter > max_attention_samples:
                break 

            
            # Post-process for visualization
            weight_slice = weight_slice.detach().cpu()
            weight_slice /= (weight_slice.sum() + 1e-8)

            weight = weight.detach().cpu()
            if not args.use_gradcam:
                # Restore the extreme clipping from ori_MST to make attention maps sharp
                weight = weight.clip(*np.quantile(weight, [0.995, 0.999]))
            else:
                # Enhance contrast: keep only top activations, zero out the rest
                p85 = np.quantile(weight.numpy(), 0.85)
                p995 = np.quantile(weight.numpy(), 0.995)
                weight = torch.clamp(weight, min=p85, max=p995)
                weight = (weight - p85) / (p995 - p85 + 1e-8)

                # Gamma correction: suppress weak activations further (gamma > 1 = darker)
                weight = weight ** 2.0

                # Suppress non-important slices using slice_score
                slice_importance = weight_slice / (weight_slice.max() + 1e-8)
                weight = weight * slice_importance

            # Overlay alpha
            cam_alpha = 0.6 if args.use_gradcam else 0.5

            # Choose colormap
            cmap = get_cmap('jet')

            # Save 
            save_image(tensor2image(source), path_out_dir/f'input_{uid}.png', normalize=True)
            save_image(tensor_cam2image(minmax_norm(source), minmax_norm(weight), alpha=cam_alpha, color_map=cmap), 
                        path_out_dir/f"overlay_{uid}.png", normalize=False)
            save_image(tensor_cam2image(minmax_norm(source), minmax_norm(weight_slice), alpha=cam_alpha, color_map=cmap), 
                        path_out_dir/f"overlay_{uid}_slice.png", normalize=False)

            has_mask = ("mask" in batch) or ("mask_0" in batch) or ("mask_1" in batch)
            if has_mask and dataset in ['LIDC']:
                save_image(tensor_cam2image(minmax_norm(source), minmax_norm(batch['mask'].detach().cpu()), alpha=0.5),
                            path_out_dir/f"overlay_{uid}_gt.png", normalize=False) 
                
        else:
            # ?®é ­äºŒå?é¡?            pred, _, _ = run_pred(model, batch, save_attn=False, use_softmax=use_tta, use_tta=use_tta)
            pred = pred.cpu()
            pred_binary = torch.argmax(pred, dim=1)
            prob_pos = pred[:, 1]

            results.extend([{
                'UID': uid,
                'GT': target[b].item(),
                'NN': pred_binary[b].item(),
                'NN_pred': prob_pos[b].item()
            } for b in range(target.shape[0])])




    if get_segmentation:
        df_seg = pd.DataFrame(results_seg)
        df = pd.DataFrame(results)
        df = pd.merge(df_seg, df, on="UID", how="left")
        print("Save segmentation results to ", path_out)
        df.to_csv(path_out/'results_seg.csv', index=False)

        for m in ["Dice", "IOU", "ASSD", "Dice_foreground", "IOU_foreground", "ASSD_foreground"]:
            if m in df.columns:
                logger.info(f"{m}: {df[m].mean():.2f}Â±{df[m].std():.2f}")



    elif not get_attention:
        df = pd.DataFrame(results)
        df.to_csv(path_out/'results.csv', index=False)

        # ==================== Compute All Metrics ====================
        y_true_lab = np.asarray(df['GT'])
        y_pred_lab = np.asarray(df['NN_pred'])
        y_pred_cls = np.asarray(df['NN'])
        n = len(df)

        # --- Accuracy (threshold=0.5) ---
        acc_raw = accuracy_score(y_true_lab, y_pred_cls)

        # --- Confusion Matrix (threshold=0.5) ---
        cm_raw = confusion_matrix(y_true_lab, y_pred_cls)
        tn, fp, fn, tp = cm_raw.ravel()

        # --- ROC-AUC + Optimal Threshold ---
        fig, axis = plt.subplots(ncols=1, nrows=1, figsize=(6,6)) 
        tprs, fprs, auc_val, thrs, opt_idx, cm_opt = plot_roc_curve(y_true_lab, y_pred_lab, axis, fontdict=fontdict)
        fig.tight_layout()
        fig.savefig(path_out/f'roc.png', dpi=300)
        plt.close(fig)

        # --- AUC P-value (Mann-Whitney U) ---
        try:
            pos_probs = np.array(y_pred_lab)[np.array(y_true_lab) == 1]
            neg_probs = np.array(y_pred_lab)[np.array(y_true_lab) == 0]
            if len(pos_probs) > 0 and len(neg_probs) > 0:
                _, p_value = mannwhitneyu(pos_probs, neg_probs, alternative='greater')
            else:
                p_value = 1.0
        except:
            p_value = 1.0

        # --- Confusion Matrix (optimal threshold) ---
        acc_opt = cm2acc(cm_opt)
        _,_, sens, spec = cm2x(cm_opt)
        df_cm = pd.DataFrame(data=cm_opt, columns=['Pred Neg', 'Pred Pos'], index=['True Neg', 'True Pos'])
        fig, axis = plt.subplots(1, 1, figsize=(4,4))
        sns.heatmap(df_cm, ax=axis, cbar=False, fmt='d', annot=True) 
        axis.set_title(f'Confusion Matrix ACC={acc_opt:.2f}', fontdict=fontdict)
        axis.set_xlabel('Prediction' , fontdict=fontdict)
        axis.set_ylabel('Ground Truth' , fontdict=fontdict)
        fig.tight_layout()
        fig.savefig(path_out/f'confusion_matrix.png', dpi=300)
        plt.close(fig)

        # --- PR-AUC ---
        pr_auc = average_precision_score(y_true_lab, y_pred_lab)
        
        # --- ECE ---
        confidences = np.maximum(y_pred_lab, 1 - y_pred_lab)
        predictions = (y_pred_lab >= 0.5).astype(int)
        accuracies_bin = (predictions == y_true_lab).astype(float)
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
            prop = in_bin.mean()
            if prop > 0:
                acc_in_bin = accuracies_bin[in_bin].mean()
                conf_in_bin = confidences[in_bin].mean()
                ece += np.abs(conf_in_bin - acc_in_bin) * prop
        
        # --- Brier Score ---
        brier_score = np.mean((y_pred_lab - y_true_lab)**2)

        # ==================== Structured Summary ====================
        sep = "=" * 60
        sep_thin = "-" * 60
        n_pos = int(np.sum(y_true_lab))
        n_neg = n - n_pos

        summary_lines = [
            "",
            sep,
            "  Evaluation Results",
            sep,
            f"  Dataset:       {dataset}",
            f"  Model:         {model_name}",
            f"  Test samples:  {n}  (Pos={n_pos}, Neg={n_neg})",
            f"  TTA:           {'ON' if use_tta else 'OFF'}",
            sep_thin,
            "  Classification Metrics",
            sep_thin,
            f"  AUC-ROC:           {auc_val:.4f} (p-value: {p_value:.4e})",
            f"  PR-AUC (AP):       {pr_auc:.4f}",
            f"  ACC (threshold=0.5):   {acc_raw:.4f}",
            f"  ACC (optimal):     {acc_opt:.4f}",
            f"  Sensitivity:       {sens:.4f}",
            f"  Specificity:       {spec:.4f}",
            sep_thin,
            "  Calibration Metrics",
            sep_thin,
            f"  ECE:               {ece:.4f}",
            f"  Brier Score:       {brier_score:.4f}",
            sep_thin,
            f"  Confusion Matrix (threshold=0.5):",
            f"    TN={tn:>5} ({tn/n*100:5.1f}%)    FP={fp:>5} ({fp/n*100:5.1f}%)",
            f"    FN={fn:>5} ({fn/n*100:5.1f}%)    TP={tp:>5} ({tp/n*100:5.1f}%)",
            "",
            f"  Confusion Matrix (optimal threshold):",
            f"    {cm_opt}",
            sep,
            f"  Results saved to: {path_out}",
            sep,
            "",
        ]
        summary = "\n".join(summary_lines)
        logger.info(summary)
