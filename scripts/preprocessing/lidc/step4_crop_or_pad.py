from pathlib import Path
import os
import re
import torchio as tio
import torch
import numpy as np
from multiprocessing import Pool
from tqdm import tqdm
from itertools import chain

# === 路徑設定（可用環境變數覆蓋） ===
# 來源：與 step1/step2 輸出一致（{patient}/{StudyUID}/{SeriesUID}/img_0.nii.gz / seg_*.nii.gz）
PATH_IN = Path(os.getenv("LIDC_PREPROC_ROOT", "/data/LIDC-IDRI/preprocessed/data")).resolve()
# 輸出：另開一個根避免覆蓋；你也可改回 preprocessed_crop/data（不建議）
PATH_OUT = Path(os.getenv("LIDC_CROP_ROOT", "/data/LIDC-IDRI/preprocessed_crop/data")).resolve()
PATH_OUT.mkdir(parents=True, exist_ok=True)

def _base_noext(p: Path) -> str:
    # 去掉 .nii.gz 或 .nii
    name = p.name
    if name.endswith('.nii.gz'):
        return name[:-7]
    if name.endswith('.nii'):
        return name[:-4]
    return p.stem

def preprocess(path_file: Path):
    path_dir = path_file.parent
    img_ref = tio.ScalarImage(path_file)

    # 保留相對於 PATH_IN 的層級
    out_dir = PATH_OUT / path_dir.relative_to(PATH_IN)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 只抓「主遮罩」：seg_<num>.nii.gz（排除 seg_<num>_<ann>.nii.gz）
    seg_main = [p for p in path_dir.glob('seg_*.nii.gz')
                if re.fullmatch(r'seg_\d+\.nii\.gz', p.name)]

    for seg_path in seg_main:
        base = _base_noext(seg_path)           # 例如 seg_12
        nod_idx = int(base.split('_')[1])      # 12

        # 以主遮罩為中心做 CropOrPad，背景填 -1024
        transform = tio.CropOrPad((256, 256, 32), mask_name='mask', padding_mode=-1024)

        # 把同一結節所有標註者遮罩一起帶著變換
        rater_masks = {p.name: tio.LabelMap(p) for p in path_dir.glob(f'{base}_*.nii.gz')}
        subject = tio.Subject(img=img_ref, mask=tio.LabelMap(seg_path), **rater_masks)
        subject = transform(subject)

        # 輸出影像與主遮罩
        subject['img'].save(out_dir / f'img_{nod_idx}.nii.gz')
        subject['mask'].save(out_dir / f'seg_{nod_idx}.nii.gz')

        # 個別標註者遮罩也輸出（保持原檔名）
        for key in subject.keys():
            if key not in ('img', 'mask'):
                subject[key].save(out_dir / key)

if __name__ == "__main__":
    # 避免與多進程爭搶 CPU
    torch.set_num_threads(1)

    # 讀入所有 img_*.nii.gz（對齊方案 A；舊版是 img.nii.gz）
    files = list(PATH_IN.rglob('img_*.nii.gz'))

    with Pool() as pool:
        for _ in tqdm(pool.imap_unordered(preprocess, files), total=len(files)):
            pass

# from pathlib import Path 
# import torchio as tio 
# import torch
# import numpy as np 
# from multiprocessing import Pool
# from tqdm import tqdm
# from itertools import chain

# def preprocess(path_file):
   
#     path_dir = path_file.parent 
#     img_ref = tio.ScalarImage(path_file)

#     # Create output directory 
#     path_out_dir = path_out/path_dir.relative_to(path_in)
#     path_out_dir.mkdir(exist_ok=True, parents=True)

   
#     for path_seg in chain(path_dir.glob('seg_[0-9].nii.gz'), path_dir.glob('seg_[0-9][0-9].nii.gz')) : # There are max. 23 nodules per series
#         nod_idx = int(path_seg.name.split('.')[0].split('_')[1])
#         base_name = path_seg.name.split('.')[0]
#         transform = tio.CropOrPad((256, 256, 32), mask_name='mask', padding_mode=-1024)
#         mask = tio.LabelMap(path_seg)
#         mask_raters = {path_seg_rater.name:tio.LabelMap(path_seg_rater) for path_seg_rater in path_dir.glob(f'{base_name}_*.nii.gz')}
#         subject = tio.Subject(img=img_ref, mask=mask, **mask_raters)
        
#         subject = transform(subject)

#         subject['img'].save(path_out_dir/f'img_{nod_idx}.nii.gz')
#         subject['mask'].save(path_out_dir/f'seg_{nod_idx}.nii.gz')
#         for filename in mask_raters.keys():
#             subject[filename].save(path_out_dir/filename)


# if __name__ == "__main__":
#     path_root = Path('/data/LIDC-IDRI/')
#     path_in = path_root/'preprocessed/data'
#     path_out = path_root/'preprocessed_crop/data'
#     path_out.mkdir(parents=True, exist_ok=True)
#     files = list(path_in.rglob('img.nii.gz'))  # Convert the iterator to a list

#     # Option 1: Multi-CPU
#     with Pool() as pool:
#         for _ in tqdm(pool.imap_unordered(preprocess, files), total=len(files)):
#             pass

    # Option 2: Single-CPU (if you need a coffee break)
    # for file in tqdm(files):
    #     preprocess(file)