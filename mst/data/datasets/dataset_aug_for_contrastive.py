import torchio as tio
from .augmentations.augmentations_3d import ImageOrSubjectToTensor, RescaleIntensity, ZNormalization

def make_spatial(image_resize=None, resample=None, image_crop=(224, 224, 32),
                 random_rotate=True, flip=True):
    return tio.Compose([
        tio.Resize(image_resize) if image_resize is not None else tio.Lambda(lambda x: x),
        tio.Resample(resample) if resample is not None else tio.Lambda(lambda x: x),
        # 固定中心裁切/補邊（建議 random_center=False，確保切片對位）
        tio.CropOrPad(image_crop, random_center=False, mask_name='mask', padding_mode='minimum')
            if image_crop is not None else tio.Lambda(lambda x: x),
        tio.RandomAffine(scales=0, degrees=(0, 0, 0, 0, 0, 90), translation=0, isotropic=True,
                         default_pad_value='minimum') if random_rotate else tio.Lambda(lambda x: x),
        tio.RandomFlip((0, 1, 2)) if flip else tio.Lambda(lambda x: x),
    ])

def make_intensity(noise=True):
    return tio.Compose([
        tio.Clamp(-1000, 1000),
        RescaleIntensity((-1, 1), in_min_max=(-1000, 1000), per_channel=True),
        tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.5),
        tio.RandomBiasField(p=0.3),
        tio.RandomNoise(std=(0, 0.08)) if noise else tio.Lambda(lambda x: x),
    ])

def make_post(to_tensor=True):
    return tio.Compose([
        ImageOrSubjectToTensor() if to_tensor else tio.Lambda(lambda x: x),
        # 你的模型若吃 [C, D, H, W]，把 TorchIO 的 [C, W, H, D] 轉一下：
        tio.Lambda(lambda s: s.set_image('img', s['img'].as_tensor().permute(0,3,2,1).contiguous())),
    ])