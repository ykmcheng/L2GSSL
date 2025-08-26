import argparse
from pathlib import Path
from datetime import datetime
import wandb 
import torch 
import torch.multiprocessing as mp 
import torchio as tio
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from torch.utils.data import DataLoader


from mst.data.datasets.dataset_3d_duke import DUKE_Dataset3D
from mst.data.datasets.dataset_3d_lidc import LIDC_Dataset3D
from mst.data.datasets.dataset_3d_mrnet import MRNet_Dataset3D
from mst.data.datasets.dataset_contrastive import CL_Module
from mst.data.datasets.dataset_aug_for_contrastive import make_spatial, make_intensity, make_post 
from mst.data.datasets.dataset_paired_views import PairedTwoView
from mst.data.datamodules import DataModule
#from mst.models.resnet import ResNet, ResNetSliceTrans
#from mst.models.dino import DinoV2ClassifierSlice
from mst.models.vicreg_model import DinoV2VICRegPretrainer, LARS


def get_dataset(name, split, **kwargs):
    if name == 'DUKE':
        return DUKE_Dataset3D(split=split, **kwargs)
    elif name == 'LIDC':
        return LIDC_Dataset3D(split=split, **kwargs)
    elif name == 'MRNet':
        return MRNet_Dataset3D(split=split, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {name}")

def exclude_bias_and_norm(p):
    return p.ndim == 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['DUKE', 'LIDC', 'MRNet'])
    parser.add_argument('--model', type=str, required=True, choices=['ResNet', 'ResNetSliceTrans', 'DinoV2ClassifierSlice'])
    parser.add_argument('--path_root_output', type=str, default='./runs', help="Root output path")
    args = parser.parse_args()

    #------------ Settings/Defaults ----------------
    current_time = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    path_run_dir = Path(args.path_root_output) / args.dataset / f'{args.model}_{current_time}_multi'
    path_run_dir.mkdir(parents=True, exist_ok=True)
    accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    torch.set_float32_matmul_precision('high')

    # ------------ Load Data ----------------
    ds_train = get_dataset(args.dataset, fold=0, split='train',
        transform=tio.Lambda(lambda x: x), image_resize=None, resample=None,  
        random_rotate=False, flip=False, noise=False, to_tensor=False, image_crop=None)

    spatial   = make_spatial(image_resize=None, resample=None, image_crop=(224,224,32),
                         random_rotate=True, flip=True)
    intensity1 = make_intensity(noise=True)
    intensity2 = make_intensity(noise=True)
    post      = make_post(to_tensor=True)

    paired = PairedTwoView(spatial, intensity1, intensity2, post)

    train_ssl = CL_Module(ds_train, paired_view_maker=paired, include_target=False)
    loader = DataLoader(train_ssl, batch_size=2, shuffle=True, num_workers=mp.cpu_count(), pin_memory=False, drop_last=True)


    model = DinoV2VICRegPretrainer(
        in_ch=1, pretrained=True, model_size='s',
        slice_fusion='transformer', use_slice_pos_emb=True,
        local_loss_coeff=1.0, global_loss_coeff=1.0, consistency=True, consistency_coeff=0.5,
    ).to('cuda')

    optimizer = LARS(
        model.parameters(), lr=0, 
        weight_decay=1e-6,
        weight_decay_filter=exclude_bias_and_norm,
        lars_adaptation_filter=exclude_bias_and_norm)

    for batch in loader:
        x1 = batch['view1'].cuda()  # [B, C, D, H, W]
        x2 = batch['view2'].cuda()
        optimizer.zero_grad()
        loss = model(x1, x2)        # 你的 VICReg pretrainer
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"[step {step}] loss={loss.item():.4f}")