from pathlib import Path 
import pandas as pd 
import torch.utils.data as data 
import torchio as tio
import torch  

from .augmentations.augmentations_3d import ImageOrSubjectToTensor, RescaleIntensity, ZNormalization, CropOrPad


class LIDC_Dataset3D(data.Dataset):
    # PATH_ROOT = Path('/home/gustav/Coscine_Public/LIDC-IDRI/')
    PATH_ROOT = Path('/data/LIDC-IDRI/')
    #PATH_ROOT = Path('/work/ykmchen1003/LIDC-IDRI/')
    LABEL = 'Malignant'

    # 9 LIDC semantic attributes (ordinal 1-5 or 1-6 scales)
    SEMANTIC_ATTRS = [
        'subtlety', 'internalStructure', 'calcification', 'sphericity',
        'margin', 'lobulation', 'spiculation', 'texture', 'malignancy',
    ]

    def __init__(
            self,
            path_root=None,
            fold = None,
            split= None,
            fraction=None,
            fraction_seed=0,
            transform = None,
            image_resize = None,
            resample = None,
            flip = False,
            random_rotate=False,
            image_crop = (224, 224, 32),
            random_center=False,
            noise=False, 
            to_tensor = True,
            target_attr = None,
            split_csv = None,
            label_col = None,
        ):
        self.target_attr = target_attr
        self.label_col = self.LABEL if label_col is None else label_col
        self.path_root = self.PATH_ROOT if path_root is None else Path(path_root)
        self.path_root_data = self.path_root/'preprocessed_crop/data'
        self.split = split
        self.to_tensor = to_tensor

        if transform is None: 
            self.transform = tio.Compose([
                tio.Resize(image_resize) if image_resize is not None else tio.Lambda(lambda x: x),
                tio.Resample(resample) if resample is not None else tio.Lambda(lambda x: x),
                tio.Lambda(lambda x: x.moveaxis(1, 2)), # Just for viewing, otherwise upside down
                CropOrPad(image_crop, random_center=random_center, mask_name='mask', padding_mode='minimum') if image_crop is not None else tio.Lambda(lambda x: x),

                tio.Clamp(-1000, 1000),
                RescaleIntensity((-1,1), in_min_max=(-1000, 1000), per_channel=True),

                # tio.Lambda(lambda x: x.moveaxis(1, 2) if torch.rand((1,),)[0]<0.5 else x ) if random_rotate else tio.Lambda(lambda x: x), # WARNING: 1,2 if Subject, 2, 3 if tensor
                tio.RandomAffine(scales=0, degrees=(0, 0, 0, 0, 0,90), translation=0, isotropic=True, default_pad_value='minimum') if random_rotate else tio.Lambda(lambda x: x),
                tio.RandomFlip((0,1,2)) if flip else tio.Lambda(lambda x: x), # WARNING: Padding mask 
                tio.Lambda(lambda x:-x if torch.rand((1,),)[0]<0.5 else x, types_to_apply=[tio.INTENSITY]) if noise else tio.Lambda(lambda x: x),
                tio.RandomNoise(std=(0, 0.1)) if noise else tio.Lambda(lambda x: x),

                ImageOrSubjectToTensor() if self.to_tensor else tio.Lambda(lambda x: x)             
            ])
        else:
            self.transform = transform


        # Get split file 
        path_csv = self.path_root/'preprocessed/splits/split.csv' if split_csv is None else Path(split_csv)
        path_or_stream = path_csv 
        self.df = self.load_split(path_or_stream, fold=fold, split=split, 
                                   fraction=fraction, fraction_seed=fraction_seed,
                                   label_col=self.label_col)
        self.item_pointers = self.df.index.tolist()

        
    def __len__(self):
        return len(self.item_pointers)
    
    def load_img(self, path_img):
        return tio.ScalarImage(path_img)

    def load_map(self, path_img):   
        return tio.LabelMap(path_img)

    def __getitem__(self, index):
        uid = self.item_pointers[index]
        item = self.df.loc[uid]
        target =  item[self.label_col]
        nodule_idx = item['nodule_idx']
        rel_path = Path(item['patient_id'])/item['study_instance_uid']/item['series_instance_uid']
        path_dir = self.path_root_data/rel_path

        filename = f'img_{nodule_idx}.nii.gz'
        img_org = self.load_img(path_dir/filename)

        filename = f'seg_{nodule_idx}.nii.gz'
        mask = self.load_map(path_dir/filename)
        
        masks = {}
        if self.split == "test":
            for ann_idx in range(item['annotation_num']):
                masks[f'mask_{ann_idx}'] = self.load_map(path_dir/f"seg_{nodule_idx}_{ann_idx}.nii.gz" ) 
                    
        
        subj = tio.Subject(img=img_org, mask=mask, **masks)
        subj = self.transform(subj)

        img = subj['img']
        
        if self.split == "test":
            masks = {key: subj[key] for key in masks.keys()}

        # Override target if target_attr is specified (for semantic probing)
        if self.target_attr is not None:
            target = int(item[self.target_attr])

        # Collect all 9 semantic attributes
        semantic = {attr: int(item[attr]) for attr in self.SEMANTIC_ATTRS if attr in item.index}

        output = {'uid':uid, 'source': img, 'mask':subj['mask'], **masks, 'target':target, 
                  'semantic': semantic,
                  'affine':img_org.affine, 'path':str(rel_path), 'filename':filename}
        for col in ['split_uid', 'loo_uid', 'heldout_annotation_idx', 'heldout_annotation_id',
                    'heldout_malignancy', 'heldout_Malignant', 'ref_reader_count',
                    'ref_malignancy_mean', 'ref_malignancy_round', 'ref_Malignant',
                    'ref_malignancies', 'all_malignancies']:
            if col in item.index:
                output[col] = item[col]
        return output
    

    @classmethod
    def load_split(cls, filepath_or_buffer=None, fold=None, split=None, 
                   fraction=None, fraction_seed=0, label_col='Malignant'):
        df = pd.read_csv(filepath_or_buffer)

        if fold is not None:
            df = df[df['Fold'] == fold]

        if split in ("pretrain", "ssl"):
            df = df[df["Split"] != "test"]
        elif split in ("train", "val", "test"):
            df = df[df['Split'] == split]
        elif split is None:
            pass
        
        if fraction is not None and fraction < 1.0:
            # Nested stratified sampling:
            # for a fixed seed, each class gets one deterministic shuffled order,
            # then smaller fractions take a prefix of larger fractions.
            # This guarantees 0.1 subset <= 0.25 subset <= 1.0 within each class.
            def take_nested_prefix(group):
                n = max(1, int(round(len(group) * fraction)))
                shuffled = group.sample(frac=1.0, random_state=fraction_seed)
                return shuffled.head(n)

            df = df.groupby(label_col, group_keys=False).apply(take_nested_prefix).reset_index(drop=True)
            dist = df[label_col].value_counts().to_dict()
            print(f"[LIDC Nested Stratified Subset] frac={fraction}, seed={fraction_seed}, "
                  f"size={len(df)}, distribution={dist}")
        return df

class LIDC_LeaveOneOutReaderDataset(LIDC_Dataset3D):
    """LIDC test dataset for leave-one-reader-out evaluation.

    Each row corresponds to one held-out annotation. The image/mask are the same
    nodule crop, `target` defaults to the binary reference label created from the
    remaining readers, and the held-out doctor's ordinal score is returned in
    `heldout_malignancy`.
    """

    def __init__(self, path_condition_csv='lidc_test_leave_one_reader_out_ge3.csv',
                 target_col='ref_Malignant', split='test', **kwargs):
        super().__init__(split_csv=path_condition_csv, split=split,
                         label_col=target_col, **kwargs)
