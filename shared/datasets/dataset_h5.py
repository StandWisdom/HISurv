# in datasets/dataset_h5.py

from __future__ import print_function, division
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
import openslide


class Whole_Slide_Bag_FP(Dataset):
    """
    从WSI中读取Patch并返回绝对 Level 0 坐标的数据集类 (最终修正版 v6)。
    """

    def __init__(self,
                 slide: openslide.OpenSlide,
                 dz,
                 address_array,
                 dz_idx,
                 custom_transforms,
                 target_patch_size=256,
                 ):
        self.slide = slide
        self.dz = dz
        self.address_array = address_array
        self.dz_idx = dz_idx
        self.custom_transforms = custom_transforms
        self.target_patch_size = target_patch_size

        self.length = self.address_array.shape[0]
        self.summary()

    def __len__(self):
        return len(self.address_array)

    def summary(self):
        print("--- Whole_Slide_Bag_FP Dataset Summary (Final Version v6) ---")
        print(f"  > Number of patches: {self.length}")
        print(f"  > Target patch size: {self.target_patch_size}x{self.target_patch_size}")
        print(f"  > Reading from DZ level: {self.dz_idx}")
        print('  Transformations: ', self.custom_transforms)
        print("---------------------------------------------------------")

    def __getitem__(self, idx):
        addr_col_row = tuple(self.address_array[idx])

        try:
            img = self.dz.get_tile(self.dz_idx, addr_col_row).convert("RGB")
        except Exception:
            img = Image.new('RGB', (self.target_patch_size, self.target_patch_size), (0, 0, 0))

        # --- 最终的、最稳健的坐标计算 ---
        # OpenSlide 的 get_tile_coordinates 已经直接给出 Level 0 的 (x, y)，
        # 因此无需再进行额外缩放转换。
        level0_coord = np.array(self.dz.get_tile_coordinates(self.dz_idx, addr_col_row)[0])
        # ------------------------------------

        # (尺寸填充和 transform 逻辑保持不变)
        if self.custom_transforms:
            img_tensor = self.custom_transforms(img)
            # 检查并填充
            if img_tensor.shape[1] < self.target_patch_size or img_tensor.shape[2] < self.target_patch_size:
                h, w = img_tensor.shape[1], img_tensor.shape[2]
                delta_w, delta_h = self.target_patch_size - w, self.target_patch_size - h
                padding = (0, 0, delta_w, delta_h)
                img_tensor = TF.pad(img_tensor, padding, fill=0, padding_mode='constant')
        else:
            img_tensor = TF.to_tensor(img)

        return img_tensor, level0_coord