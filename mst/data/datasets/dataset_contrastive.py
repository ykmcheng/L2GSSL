import torch.utils.data as data
import torchio as tio

class CL_Module(data.Dataset):
    """
    把原本的 LIDC_Dataset3D 包起來，輸出兩個視角：
    item = {'view1': Tensor[C,D,H,W], 'view2': Tensor[C,D,H,W], 'uid': ..., 'target': ...}
    """
    def __init__(self, base_ds, paired_view_maker, image_key='img', include_target=False):
        """
        base_ds: 建議用 LIDC_Dataset3D(transform=tio.Lambda(lambda x: x), random_rotate=False, flip=False, noise=False, to_tensor=False)
                 讓增強都交給 paired_view_maker。
        paired_view_maker: PairedTwoView(...)，見上。
        """
        self.base = base_ds
        self.paired = paired_view_maker
        self.image_key = image_key
        self.include_target = include_target

    def __len__(self): return len(self.base)

    def __getitem__(self, i):
        base_item = self.base[i]
        # 用 base 的輸出重建一個 Subject（確保帶到 mask，以利基於 mask 的裁切）
        subj = tio.Subject(img=base_item['source'], mask=base_item['mask'])
        s1, s2 = self.paired(subj)  # 兩個視角的 Subject（已轉 tensor/軸向）

        out = {
            'view1': s1['img'],   # Tensor [C,D,H,W]
            'view2': s2['img'],
            'uid':  base_item['uid'],
        }
        if self.include_target and 'target' in base_item:
            out['target'] = base_item['target']
        return out