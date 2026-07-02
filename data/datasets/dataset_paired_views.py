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
    def __init__(self,
                 intensity_tfm_1: tio.Transform,
                 intensity_tfm_2: tio.Transform,
                 post=None):

        self.int1 = intensity_tfm_1 or tio.Compose([])
        self.int2 = intensity_tfm_2 or tio.Compose([])
        self.post = post


    def __call__(self, subject: tio.Subject):
        # Each view gets an INDEPENDENT seed so intensity augmentations differ.
        # (The same-seed pattern is only needed when you have shared spatial
        #  transforms like crop/flip that must stay aligned between views.
        #  Here int1/int2 are purely intensity → must be different.)
        seed1 = torch.randint(0, 2**31 - 1, (1,)).item()
        seed2 = torch.randint(0, 2**31 - 1, (1,)).item()

        set_all_seeds(seed1)
        s1 = self.int1(copy.deepcopy(subject))
        set_all_seeds(seed2)
        s2 = self.int2(copy.deepcopy(subject))

        return s1, s2

