import math
import os
import shutil
import time
import xml.etree.ElementTree as ET
from xml.dom import minidom
import multiprocessing as mp
import cv2
import matplotlib.pyplot as plt
import numpy as np
import openslide
from PIL import Image
import pdb
import h5py
import math
from wsi_core.wsi_utils import savePatchIter_bag_hdf5, initialize_hdf5_bag, coord_generator, save_hdf5, sample_indices, \
    screen_coords, isBlackPatch, isWhitePatch, to_percentiles
import itertools
from wsi_core.util_classes import isInContourV1, isInContourV2, isInContourV3_Easy, isInContourV3_Hard, \
    Contour_Checking_fn, isInContourV3_2points, isInContourV3_3points, isInContourV3_Center
from utils.file_utils import load_pkl, save_pkl
from openslide import open_slide, ImageSlide
import imageio.v2 as imageio
import copy
import random
import math
import glob
from openslide.deepzoom import DeepZoomGenerator

min_contours_perimeter_rate = 13


def scaleContourDim(contours, scale):
    return [np.array(cont / scale, dtype='int32') for cont in contours]


def scaleHolesDim(contours, scale):
    return [[np.array(hole / scale, dtype='int32') for hole in holes] for holes in contours]


## 可视化jet映射的时候分开一点
def sevide_color(nii):
    n = int(np.max(nii))
    k = int(np.ceil(n / 2))

    a = [i for i in range(1, (k + 1))]
    b = [i for i in range(k + 1, n + 1)]
    random.shuffle(a)
    random.shuffle(b)

    mask = copy.deepcopy(nii)
    cnt = 0
    for i in range(1, n + 1):
        if i % 2 == 1:
            nii[mask == i] = a[cnt]
        else:
            nii[mask == i] = b[cnt]
            cnt += 1
    return nii


def norm(img_arr):
    # print(np.max(img_arr), np.min(img_arr))
    if np.max(img_arr) == np.min(img_arr):
        img_arr = np.zeros(img_arr.shape)
        return img_arr.astype(np.uint8)
    img_arr = 255 * (img_arr - np.min(img_arr)) / (np.max(img_arr) - np.min(img_arr))  # 0-255
    img_arr = img_arr.astype(np.uint8)
    return img_arr


def grey2color_jet(img):
    img = sevide_color(img)
    if np.max(img) != 255 or np.min(img) != 0:
        # print(np.max(img),np.min(img))
        img = norm(img)
    else:
        img = img.astype(np.uint8)

    image_np = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    image_np = cv2.applyColorMap(image_np, cv2.COLORMAP_JET)

    image_np[img == 0] = 0
    return image_np


## DeepZoomGenerator的address转换readreigon起始坐标
def address2get_crood(address, patch_size):
    x, y = address
    xc = patch_size * x
    yc = patch_size * y
    return xc, yc


## 根据勾画做出mask并保存为预览图
def draw_contours(WSI_object, out_pth, out_name):
    """
    绘制组织轮廓并保存mask图像
    
    修复：
    1. 确保所有numpy数组内存连续（解决OpenCV drawContours错误）
    2. 添加异常处理（画图失败不应影响patch提取）
    """
    try:
        # shutil.rmtree(f'{out_pth}', ignore_errors=True)
        os.makedirs(f'{out_pth}', exist_ok=True)

        contours_tissue = WSI_object.contours_tissue
        mskk = np.zeros(WSI_object.img_otsu.shape)
        max_len = -1
        for x in contours_tissue:
            max_len = max(max_len, len(x))
        # cv2.fillPoly(mskk, contours_tissue, 255)
        for x in contours_tissue:
            cv2.fillPoly(mskk, [x], 255)
            # if len(x) >= max_len / min_contours_perimeter_rate:  # 大组织加入，小组织扔掉
            #     cv2.fillPoly(mskk, [x], 255)

        holes_tissue = WSI_object.holes_tissue
        for x in holes_tissue:
            cv2.fillPoly(mskk, x, 0)

        mskk = mskk.astype(np.uint8)

        mskk[mskk != 0] = 1
        mkkk = np.asarray([mskk, mskk, mskk])
        mkkk = np.moveaxis(mkkk, 0, -1)
        
        # ========== 关键修复：确保内存连续 ==========
        mkkk = np.ascontiguousarray(mkkk)
        org_img = np.ascontiguousarray(WSI_object.org_img)
        # ============================================
        
        otsu_img_med = org_img * mkkk

        # 白色背景
        background_pixels = (otsu_img_med == 0).all(axis=2)
        otsu_img_med[background_pixels] = [255, 255, 255]

        print('image save shape')
        print(otsu_img_med.shape)
        print(org_img.shape)

        imageio.imsave(f'{out_pth}/{out_name}_org.png', org_img)
        imageio.imsave(f'{out_pth}/{out_name}_masked.png', otsu_img_med)

        color = (0, 255, 0)
        hole_color = (0, 0, 255)
        
        # ========== 关键修复：复制一份并确保连续 ==========
        imm = np.ascontiguousarray(org_img.copy())
        
        # 确保是uint8类型
        if imm.dtype != np.uint8:
            imm = imm.astype(np.uint8)
        
        # 如果是RGBA，转RGB
        if len(imm.shape) == 3 and imm.shape[2] == 4:
            imm = np.ascontiguousarray(imm[:, :, :3])
        # ================================================

        line_sick = 6
        for x in contours_tissue:
            # 再次确保连续性（OpenCV非常挑剔）
            if not imm.flags['C_CONTIGUOUS']:
                imm = np.ascontiguousarray(imm)
            imm = cv2.drawContours(imm, [x], -1, color, line_sick)
        
        # for x in holes_tissue:
        #     imm = cv2.drawContours(imm, x, -1, hole_color, line_sick)
        
        imageio.imsave(f'{out_pth}/{out_name}_contoursed.png', imm)
        
    except Exception as e:
        # 画图失败不应该影响patch提取，只打印警告
        print(f"[Warning] ⚠️  Failed to draw contours for {out_name}: {str(e)}")
        print(f"[Warning] ⚠️  Mask图像生成失败，但不影响patch提取，继续运行...")
        return

    #### 超像素分割
    # from skimage.segmentation import slic
    # segments = slic(otsu_img_med, n_segments=50)
    # segments_jet = grey2color_jet(segments)
    # org_segments_jet=copy.deepcopy(segments_jet)
    # segments_jet *= mkkk
    # segments_jet = segments_jet.astype(np.uint8)
    # mask_img = 0.9 * segments_jet + otsu_img_med
    # # mask_img[mask_img>255]=255
    # mask_img *= mkkk
    # mask_img = mask_img.astype(np.uint8)
    # imageio.imsave(f'{out_pth}/slic_mask.png', segments_jet)
    # imageio.imsave(f'{out_pth}/slic_masked_wsi.png', mask_img)
    # imageio.imsave(f'{out_pth}/slic_all.png', org_segments_jet)


class check_isInContour():  # 单个勾画判断
    def __init__(self, target_rate, otsu_rate, contours_tissue, patch_size):
        scale = target_rate / otsu_rate
        # print(contours_tissue)
        contours_tissue = [np.array(cont * scale, dtype='int32') for cont in contours_tissue]
        # print(contours_tissue)
        contours_tissue = np.array(contours_tissue)
        contours_tissue.resize((contours_tissue.shape[0], 2))
        # print('contours_tissue.shape',contours_tissue.shape)
        self.check_fn = isInContourV3_Center(contours_tissue, patch_size)

    def __call__(self, address):
        return self.check_fn(address)


class check_isInHole():  # 单个勾画判断
    def __init__(self, target_rate, otsu_rate, holes_tissue, patch_size):
        # fin_holes_tissue = []
        # for x in holes_tissue:
        #     if x!=[]:
        #         fin_holes_tissue.append(x)
        fin_holes_tissue = holes_tissue
        self.fin_holes_tissue = fin_holes_tissue

        scale = target_rate / otsu_rate
        # print(contours_tissue)
        fin_holes_tissue = [np.array(cont * scale, dtype='int32') for cont in holes_tissue]
        # print('fin_holes_tissue',fin_holes_tissue)
        fin_holes_tissue = np.array(fin_holes_tissue)
        fin_holes_tissue.resize((fin_holes_tissue.shape[0], 2))
        # print('contours_tissue.shape',contours_tissue.shape)
        self.check_fn = isInContourV3_Center(fin_holes_tissue, patch_size)

    def __call__(self, address):
        return self.check_fn(address)


class check_all_isInContour():  # 所有的勾画判断，加上筛选条件
    def __init__(self, target_rate, otsu_rate, contours_tissues, holes_tissue, patch_size):
        self.patch_size = patch_size
        fin_contours_tissue = []
        max_len = -1
        for x in contours_tissues:
            max_len = max(max_len, len(x))
        for x in contours_tissues:
            if len(x) >= max_len / min_contours_perimeter_rate:  # 大组织加入，小组织扔掉
                fin_contours_tissue.append(x)
        # print('len(fin_contours_tissue)',len(fin_contours_tissue))
        self.fin_contours_tissue = fin_contours_tissue

        ck_list = []
        for ct in fin_contours_tissue:
            ck_list.append(
                check_isInContour(target_rate=target_rate, otsu_rate=otsu_rate, contours_tissue=ct,
                                  patch_size=patch_size))

        ck_list_hole = []
        for ct in holes_tissue:
            if ct != []:
                for k in ct:  # holes_tissue的格式不同，是按组织勾画的分布搞得，我们只要看看是否在里面就行了
                    ck_list_hole.append(check_isInHole(target_rate=target_rate, otsu_rate=otsu_rate, holes_tissue=k,
                                                       patch_size=patch_size))

        self.check_fn_list = ck_list
        self.check_hole_list = ck_list_hole

    ## DeepZoomGenerator的address转换readreigon起始坐标
    def address2get_crood(self, address):
        x, y = address
        xc = self.patch_size * x
        yc = self.patch_size * y
        return xc, yc

    def __call__(self, address):
        crood = self.address2get_crood(address)
        flag = False
        for idx, x in enumerate(self.check_fn_list):
            if x(crood) != 0:
                flag = True
                break
        if flag and self.check_hole_list != []:
            for x in self.check_hole_list:
                if x(crood) != 0:
                    flag = False
        return flag
