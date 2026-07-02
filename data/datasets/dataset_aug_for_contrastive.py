import torchio as tio
import torch
from .augmentations.augmentations_3d import ImageOrSubjectToTensor, RescaleIntensity, ZNormalization

def view_aug(gamma=True, bias=True, blur=True, affine=True, noise=True):
    return tio.Compose([
        tio.RandomGamma(log_gamma=(-0.2, 0.2), p=0.3) if gamma else tio.Lambda(lambda x: x),
        # 0.3 prob of applying gamma correction(模擬不同掃描參數)
        tio.RandomBiasField(coefficients=0.5, p=0.2) if bias else tio.Lambda(lambda x: x),
        # 0.2 prob of applying bias field(模擬強度不均勻)
        tio.RandomBlur(std=(0, 1.0), p=0.2) if blur else tio.Lambda(lambda x: x),
        # 0.2 prob of applying gaussian blur(模擬影像模糊)
        tio.RandomAffine(
            scales=(0.95, 1.05),
            degrees=10,       
            translation=0,      
            isotropic=True,
            default_pad_value='minimum',
            p=0.5
        ) if affine else tio.Lambda(lambda x: x),
        #tio.RandomFlip((0,1,2)) if is_train else tio.Lambda(lambda x: x), # WARNING: Padding mask 
        tio.RandomNoise(std=(0, 0.05), p=0.3) if noise else tio.Lambda(lambda x: x),
    ])

def make_post_tensor(norm: str | None = None, eps: float = 1e-6, dtype=torch.float32):
    """
    norm: None | 'zscore' | 'minmax'
    - None: 只做 dtype/contiguous
    - 'zscore': 以 volume 為單位做 Z-Score
    - 'minmax': 映到 [-1, 1]
    """
    def _post(x: torch.Tensor) -> torch.Tensor:
        # x 來自 PairedTwoView，已是 [C, D, H, W]
        x = x.to(dtype).contiguous()
        if norm == 'zscore':
            m = x.mean()
            s = x.std(unbiased=False)
            x = (x - m) / (s + eps)
        elif norm == 'minmax':
            minv = x.amin()
            maxv = x.amax()
            x = (x - minv) / (maxv - minv + eps) * 2 - 1
        return x
    return _post