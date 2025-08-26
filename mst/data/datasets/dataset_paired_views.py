import copy, random
import numpy as np
import torch
import torch.utils.data as data
import torchio as tio


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

class PairedTwoView:
    """
    套用相同『空間幾何』到兩個視角，然後各自套『強度』增強。
    spatial_tfm: 只放會影響幾何對位的東西 (Crop/Pad, Affine, Flip, Resample, Resize 等)
    intensity_tfm_{1,2}: 強度/對比/雜訊等（不改幾何）
    post_tfm: 把 TorchIO Subject 轉成 Tensor、調整軸向等（如果需要）
    """
    def __init__(self, spatial_tfm: tio.Transform,
                 intensity_tfm_1: tio.Transform,
                 intensity_tfm_2: tio.Transform,
                 post_tfm: tio.Transform | None = None):
        self.spatial = spatial_tfm or tio.Compose([])
        self.int1 = intensity_tfm_1 or tio.Compose([])
        self.int2 = intensity_tfm_2 or tio.Compose([])
        self.post = post_tfm or tio.Compose([])

    def __call__(self, subject: tio.Subject):
        # 同一個種子，保證兩次空間變換一致
        seed = torch.randint(0, 2**31 - 1, (1,)).item()
        set_all_seeds(seed)
        s1 = self.spatial(copy.deepcopy(subject))
        set_all_seeds(seed)
        s2 = self.spatial(copy.deepcopy(subject))

        # 各自的強度增強f
        s1 = self.int1(s1)
        s2 = self.int2(s2)

        # 後處理（轉 tensor / 調軸）
        s1 = self.post(s1)
        s2 = self.post(s2)
        return s1, s2

