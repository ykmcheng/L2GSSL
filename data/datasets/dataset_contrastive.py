import torch.utils.data as data
import torchio as tio
import torch

# class CL_Module(data.Dataset):
#     """
#     把原本的 LIDC_Dataset3D 包起來，輸出兩個視角：
#     item = {'view1': Tensor[C,D,H,W], 'view2': Tensor[C,D,H,W], 'uid': ..., 'target': ...}
#     """
#     def __init__(self, base_ds, paired_view_maker, include_target=False):
#         self.base = base_ds
#         self.paired = paired_view_maker
#         self.include_target = include_target

#     def __getitem__(self, i):
        
#         base_item = self.base[i]
#         # 用 base 的 ScalarImage / mask 建一個 Subject（供 TorchIO 幾何/強度用）

#         # for which need mask even if None
#         #subj = tio.Subject(img=base_item['source'], mask=base_item.get('mask', None))
        
#         # for which does not need mask
#         subj = tio.Subject(img=base_item['source'])
#         # ★ 現在會拿到兩個 Tensor：[C, D, H, W]
#         v1, v2 = self.paired(subj)
        
#         out = {'view1': v1, 'view2': v2, 'uid': base_item.get('uid', i)}
#         if self.include_target and 'target' in base_item:
#             out['target'] = base_item['target']
#         return out

#     def __len__(self):
#         return len(self.base)

def subject_to_tensor_CDHW(s: tio.Subject) -> torch.Tensor:
    t = s["img"].data  # TorchIO: [C,H,W,D]
    if t.dim() != 4:
        raise TypeError(f"Expected [C,H,W,D], got {tuple(t.shape)}")
    return t.permute(0, 3, 2, 1).contiguous().float() 

import torch
import torch.utils.data as data
import torchio as tio

class CL_Module(data.Dataset):
    """
    base_ds[i] 預期回傳 dict，至少包含:
      - 'source': torch.Tensor 或 tio.Image
      - （可選）'affine': 4x4
      - （可選）'uid' / 'target'
    輸出:
      {'view1': Tensor[C,D,H,W], 'view2': Tensor[C,D,H,W], 'uid': ..., ('target': ...)}
    """
    def __init__(self, base_ds, paired_view_maker, include_target=False, return_none_on_bad=False, post=None):
        self.base = base_ds
        self.paired = paired_view_maker
        self.include_target = include_target
        self.return_none_on_bad = return_none_on_bad
        self.post = post

    @staticmethod
    def _to_scalar_image(source, affine=None) -> tio.ScalarImage:
        # 已經是 TorchIO Image 直接用
        if isinstance(source, tio.Image):
            # 確保是 ScalarImage（強度影像）
            return source if isinstance(source, tio.ScalarImage) else tio.ScalarImage(tensor=source.data, affine=source.affine)

        if source is None:
            raise TypeError("base_item['source'] is None")

        if not torch.is_tensor(source):
            raise TypeError(f"Unsupported source type: {type(source)}")

        t = source


        if t.dim() == 3:
            # [D,H,W] -> [1,H,W,D]
            t = t.unsqueeze(0)                # [1,D,H,W]
            t = t.permute(0, 2, 3, 1)         # [1,H,W,D]
        elif t.dim() == 4:
            C, a, b, c = t.shape
            if a <= 512 and b > 32 and c > 32:
                t = t.permute(0, 2, 3, 1)
            else:
                pass
        elif t.dim() == 5:
            t = t[0]
            if t.dim() == 4:
                t = t.permute(0, 2, 3, 1)
        else:
            raise TypeError(f"Unsupported tensor shape: {tuple(t.shape)}")
        t = t.contiguous()
        if affine is None:
            affine = torch.eye(4)

        return tio.ScalarImage(tensor=t, affine=affine)

    def __getitem__(self, i):
        base_item = self.base[i]

        if base_item is None:
            if self.return_none_on_bad:
                return None
            raise TypeError("base_item is None")

        try:
            img = self._to_scalar_image(
                base_item.get("source", None),
                affine=base_item.get("affine", None)
            )
            subj = tio.Subject(img=img)

            v1, v2 = self.paired(subj)  
            v1 = subject_to_tensor_CDHW(v1)
            v2 = subject_to_tensor_CDHW(v2)
            if callable(self.post):
                v1 = self.post(v1)
                v2 = self.post(v2)
            out = {"view1": v1, "view2": v2, "uid": base_item.get("uid", i)}
            if self.include_target and "target" in base_item:
                out["target"] = base_item["target"]
            return out

        except Exception as e:

            if self.return_none_on_bad:
                return None
            raise

    def __len__(self):
        return len(self.base)
