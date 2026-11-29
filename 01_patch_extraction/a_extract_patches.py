import copy
import json
from multiprocessing import Pool
import argparse
import os
import re
import shutil
import sys
from unicodedata import normalize
import pickle
from patch_runtime import ordered_yaml
import openslide
from openslide import open_slide, ImageSlide
from openslide.deepzoom import DeepZoomGenerator
import yaml
from argparse import Namespace
import cv2
from utils.seg_patch_utils import *
import pickle
import sys, os  # 热补丁片段插入

# ========== 已移除SDPC支持（针对SVS优化）==========
# SVS格式使用OpenSlide原生支持，无需额外依赖
SDPC_AVAILABLE = False
# ==================================================

# ---- Hot-fix: 禁用项目自带的 transformers_local，并补全 HF_HUB_CACHE ----
# 1) 移除已加载的 transformers_local 模块，防止覆盖官方 transformers
sys.modules.pop('transformers_local', None)
# 2) 移除 sys.path 中可能指向 transformers_local 的目录（可重复执行但影响极小）
sys.path = [p for p in sys.path if 'transformers_local' not in p]

# 3) 若使用新版 huggingface_hub，补齐旧接口 HF_HUB_CACHE 以保持向后兼容
try:
    import huggingface_hub as _hh

    if not hasattr(_hh, 'HF_HUB_CACHE'):
        # 默认为 ~/.cache/huggingface，与 huggingface 库一致
        _default_cache = os.path.expanduser(os.getenv('HF_HOME', '~/.cache/huggingface'))
        setattr(_hh, 'HF_HUB_CACHE', _default_cache)
except ImportError:
    # huggingface_hub 尚未安装；后续如有需要会报更直观的错误
    pass
# ---------------------------------------------------------------------------

VIEWER_SLIDE_NAME = 'slide'


def open_slide_universal(slide_path):
    """
    优化版切片文件打开函数（针对SVS格式）

    Args:
        slide_path: 切片文件路径

    Returns:
        slide对象（OpenSlide）

    优化点：
    1. 移除SDPC相关代码
    2. 添加MPP自动修正（处理nm→μm单位错误）
    3. 添加详细的元数据验证
    """
    # 直接使用OpenSlide打开（支持SVS/NDPI/TIFF等）
    slide = open_slide(slide_path)

    # ========== 关键优化：MPP自动修正 ==========
    try:
        mpp_x = float(slide.properties.get('openslide.mpp-x', 0))
        mpp_y = float(slide.properties.get('openslide.mpp-y', 0))

        # 检测并修正单位错误（某些转换工具会输出nm而非μm）
        if mpp_x > 10:  # 正常范围：0.1-2.0 μm/pixel
            print(f"[MPP修正] 检测到异常MPP值: {mpp_x:.2f}")
            mpp_x = mpp_x / 1000.0
            mpp_y = mpp_y / 1000.0
            print(f"[MPP修正] 自动修正为: {mpp_x:.4f} μm/pixel (假设原单位为nm)")

            # 动态修改properties（用于后续计算）
            slide.properties._dict['openslide.mpp-x'] = str(mpp_x)
            slide.properties._dict['openslide.mpp-y'] = str(mpp_y)

        # 计算对应倍率
        mag = 10.0 / mpp_x if mpp_x > 0 else 0
        print(f"[MPP信息] {os.path.basename(slide_path)}: MPP={mpp_x:.4f} μm/pixel, 倍率≈{mag:.1f}x")

        # 合理性检查
        if mpp_x < 0.1 or mpp_x > 2.0:
            print(f"[警告] ⚠️  MPP值超出正常范围 (0.1-2.0): {mpp_x:.4f}")
            print(f"[警告] ⚠️  请检查扫描参数或手动设置base_mag")

    except (KeyError, ValueError) as e:
        print(f"[警告] 无法读取MPP元数据: {e}")
        print(f"[警告] 将使用配置文件中的base_mag参数")

    return slide


class DeepZoomImageTiler(object):

    def __init__(self, slide, slide_name, dz, basename, target_levels, mag_base, format, contours_tissue, holes_tissue,
                 seg_rate, tile_size, patient_id=None, target_patch_size=None,
                 coords_only=False, flat_slide_layout=False):
        self.slide = slide  # 保存slide对象，用于直接调用read_region
        self.slide_name = slide_name
        self.patient_id = patient_id or slide_name  # 如果没有提供patient_id，使用slide_name
        self._dz = dz
        self._basename = basename
        self._format = format
        self._processed = 0
        self._target_levels = target_levels
        self._mag_base = int(mag_base)
        self.contours_tissue = contours_tissue
        self.holes_tissue = holes_tissue
        self.seg_rate = seg_rate
        self.tile_size = tile_size
        self.coords_only = coords_only
        self.flat_slide_layout = flat_slide_layout

        # ========== 新增：固定物理视野支持 ==========
        self.target_patch_size = target_patch_size  # 目标输出尺寸（如512）
        self.enable_fov_normalization = (target_patch_size is not None and target_patch_size != tile_size)

        if self.enable_fov_normalization:
            print(f"[固定物理视野] 启用自适应提取模式")
            print(f"  - 提取尺寸: {tile_size}x{tile_size} (根据实际倍率调整)")
            print(f"  - 输出尺寸: {target_patch_size}x{target_patch_size} (统一上采样)")
            print(f"  - 目的: 保证所有patch代表相同的物理面积")

    def run(self):
        self._write_tiles()

    def _write_tiles(self):
        target_levels = [self._dz.level_count - i - 1 for i in self._target_levels]
        # mag_list = [int(self._mag_base / 2 ** i) for i in self._target_levels]
        mag_list = [self._mag_base / 2 ** i for i in self._target_levels]
        mag_list = [f"{str(x).rstrip('0').rstrip('.')}x" for x in mag_list]
        # print('mag_list',mag_list, file=sys.stderr)
        mag_idx = -1
        for level in range(self._dz.level_count):  # 不同倍率
            if not (level in target_levels):  # 从0~18遍历，选取想要的层面
                continue
            mag_idx += 1

            # 修复：使用病人编号/切片名称的嵌套结构
            if self.flat_slide_layout:
                save_dir = f"{self._basename}/patches/{self.slide_name}"
            else:
                save_dir = f"{self._basename}/patches/{self.patient_id}/{self.slide_name}"
            pkl_pth = f"{save_dir}/{str(mag_list[mag_idx])}.pkl"
            if os.path.exists(pkl_pth):
                print(f"{self.slide_name} {str(mag_list[mag_idx])} already existed")
                continue
            print(f'Procssing {str(mag_list[mag_idx])} index={level}', file=sys.stderr)

            addresses = []

            target_rate = float(mag_list[mag_idx].rstrip('x'))
            ### 建立轮廓选择class
            check_fn = check_all_isInContour(target_rate=target_rate, otsu_rate=self.seg_rate,
                                             contours_tissues=self.contours_tissue,
                                             holes_tissue=self.holes_tissue, patch_size=self.tile_size)
            # --- 若未检测到任何轮廓，降级为“全图遍历 + min_tissue_percent 灰度过滤” ---
            if len(self.contours_tissue) == 0:
                print(f"[Warn] No tissue contour detected for {self.slide_name}, fallback to gray-filter only.")
                check_fn = lambda pos: True  # 跳过轮廓过滤
            # -------------------------------------------------------------------------
            self.check_fn = check_fn

            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            cols, rows = self._dz.level_tiles[level]
            total_tiles = cols * rows

            # ========== 诊断计数器 ==========
            contour_rejected = 0
            tissue_percent_rejected = 0
            filter_error_count = 0
            debug_samples = []
            # ================================

            print(f"\n{'=' * 70}")
            print(f"[开始切片过滤] {self.slide_name} @ {mag_list[mag_idx]}")
            print(f"  网格尺寸: {cols} x {rows} = {total_tiles} 个tiles")
            print(f"  检测到的组织轮廓数: {len(self.contours_tissue)}")

            tissue_thresh = getattr(args, 'min_tissue_percent', None)
            if tissue_thresh is not None:
                print(f"  组织百分比阈值: {tissue_thresh:.3f} (背景灰度阈值: 210)")
            else:
                print(f"  组织百分比阈值: 未启用")
            print(f"{'=' * 70}\n")

            # 进度显示间隔
            progress_interval = max(1, total_tiles // 20)  # 每5%打印一次
            processed = 0

            for row in range(rows):
                for col in range(cols):
                    processed += 1

                    # 进度显示
                    if processed % progress_interval == 0 or processed == total_tiles:
                        progress = processed / total_tiles * 100
                        print(f"  [进度] {progress:.1f}% ({processed}/{total_tiles}) | "
                              f"已接受: {len(addresses)}, "
                              f"轮廓拒绝: {contour_rejected}, "
                              f"组织%拒绝: {tissue_percent_rejected}",
                              flush=True)

                    # 第一步：轮廓过滤
                    if not check_fn((col, row)):
                        contour_rejected += 1
                        continue  # 背景或空洞

                    # 第二步：基于灰度背景百分比的二次过滤
                    if tissue_thresh is not None:
                        try:
                            # DeepZoom provides the requested virtual magnification
                            # even when the native WSI pyramid jumps 1x -> 4x.
                            # Using get_best_level/read_region directly here can
                            # otherwise turn a requested 20x tile into a 10x tile.
                            tile_pil = self._dz.get_tile(level, (col, row)).convert('RGB')
                            tile_np = np.array(tile_pil)

                            # 物理切除Alpha通道并转灰度
                            if len(tile_np.shape) == 3:
                                if tile_np.shape[2] == 4:
                                    tile_np = tile_np[:, :, :3]
                                tile_np = np.dot(tile_np[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)

                            bg_ratio = (tile_np > 210).mean()
                            tissue_ratio = 1 - bg_ratio

                            # 保存前5个样本用于调试
                            if len(debug_samples) < 5:
                                debug_samples.append({
                                    'pos': (col, row),
                                    'tissue_ratio': tissue_ratio,
                                    'mean_intensity': tile_np.mean(),
                                    'bg_ratio': bg_ratio,
                                    'accepted': tissue_ratio >= tissue_thresh
                                })

                            if tissue_ratio < tissue_thresh:
                                tissue_percent_rejected += 1
                                continue  # 组织比例不足
                        except Exception as e:
                            filter_error_count += 1
                            if filter_error_count <= 3:  # 只打印前3个错误
                                print(f"  [警告] 过滤检查失败 at ({col},{row}): {e}", flush=True)
                            continue
                    # -----------------------------------------
                    addresses.append([col, row])

            addresses = np.array(addresses)

            # ========== 打印详细统计 ==========
            print(f"\n{'=' * 70}")
            print(f"[过滤结果统计] {self.slide_name} @ {mag_list[mag_idx]}")
            print(f"  总tiles数: {total_tiles}")
            print(f"  轮廓过滤拒绝: {contour_rejected} ({contour_rejected / total_tiles * 100:.1f}%)")
            if tissue_thresh is not None:
                print(
                    f"  组织%过滤拒绝: {tissue_percent_rejected} ({tissue_percent_rejected / total_tiles * 100:.1f}%)")
            if filter_error_count > 0:
                print(f"  过滤错误数: {filter_error_count}")
            print(f"  ✓ 最终接受: {len(addresses)} ({len(addresses) / total_tiles * 100:.1f}%)")

            # 打印样本调试信息
            if debug_samples:
                print(f"\n  样本tiles调试信息 (前5个通过轮廓过滤的):")
                for sample in debug_samples:
                    status = "✓ 接受" if sample['accepted'] else "✗ 拒绝"
                    print(f"    位置{sample['pos']}: 组织比={sample['tissue_ratio']:.3f}, "
                          f"背景比={sample['bg_ratio']:.3f}, "
                          f"平均灰度={sample['mean_intensity']:.1f} [{status}]")

            # ⚠️ 警告：补丁数量过少
            if len(addresses) < 50:
                print(f"\n  ⚠️  警告: 补丁数量非常少 ({len(addresses)} 个)!")
                print(f"  可能的原因:")
                if len(self.contours_tissue) == 0:
                    print(f"    ❌ 未检测到组织轮廓 (检查mask图像)")
                    print(f"       → 查看: {self._basename}/masks/{self.patient_id}/{self.slide_name}.jpg")
                if contour_rejected > total_tiles * 0.9:
                    print(f"    ❌ 大部分tiles被轮廓过滤拒绝 ({contour_rejected / total_tiles * 100:.1f}%)")
                    print(f"       → 可能是OTSU分割失败，建议检查mask图像")
                if tissue_thresh is not None and tissue_percent_rejected > total_tiles * 0.5:
                    print(f"    ❌ 大量tiles被组织%过滤拒绝 ({tissue_percent_rejected / total_tiles * 100:.1f}%)")
                    print(f"       → 当前阈值: min_tissue_percent={tissue_thresh}")
                    print(f"       → 建议: 降低到0.05或注释掉该参数")
                    print(f"       → 或者: 降低背景灰度阈值(当前210，可改为180)")
                if filter_error_count > 10:
                    print(f"    ❌ 大量过滤错误 ({filter_error_count})")
                    print(f"       → 可能是读取tile时出错")

            print(f"{'=' * 70}\n")
            # ========== 第二阶段：提取并保存patches ==========
            if len(addresses) == 0:
                print(f"  ⚠️  跳过保存: 没有patches被接受\n")
                continue

            # Coordinate-only mode preserves the exact filtering and DeepZoom
            # geometry while avoiding multi-gigabyte serialized RGB arrays.
            # The downstream feature extractor reads patches directly from the
            # WSI, so Level-0 top-left coordinates are the only required data.
            if self.coords_only:
                coords = []
                for col, row in addresses:
                    tile_coords = self._dz.get_tile_coordinates(level, (int(col), int(row)))
                    coords.append([tile_coords[0][0], tile_coords[0][1]])

                coords = np.asarray(coords, dtype=np.int64)
                if len(coords) != len(addresses):
                    raise RuntimeError(
                        f"Coordinate conversion mismatch: {len(coords)} != {len(addresses)}"
                    )

                save_dict = {
                    "coords": coords,
                    "addresses": addresses,
                    "information": {
                        "wsi_name": self.slide_name,
                        "magnification": mag_list[mag_idx],
                        "patch_size": self.tile_size,
                        "patch_count": len(addresses),
                        "DeepZoomGenerator_idx": level,
                        "virtual_downsample": (
                            self.slide.level_dimensions[0][0] / self._dz.level_dimensions[level][0]
                        ),
                        "coordinate_level": 0,
                        "coordinate_semantics": "top_left",
                        "coords_only": True,
                    },
                }
                with open(pkl_pth, 'wb') as f:
                    pickle.dump(save_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
                print(f"✓ 坐标保存完成: {pkl_pth}")
                print(f"✓ {self.slide_name}: {str(mag_list[mag_idx])} patch数量: {len(addresses)}\n")
                continue

            print(f"\n[开始提取patches] 共 {len(addresses)} 个...")
            patches = []
            coords = []
            extraction_errors = 0
            extraction_progress_interval = max(1, len(addresses) // 10)  # 每10%打印一次

            for idx, addr in enumerate(addresses):
                col, row = addr

                # 进度显示
                if (idx + 1) % extraction_progress_interval == 0 or (idx + 1) == len(addresses):
                    progress = (idx + 1) / len(addresses) * 100
                    print(f"  [提取进度] {progress:.1f}% ({idx + 1}/{len(addresses)}) | "
                          f"成功: {len(patches)}, 错误: {extraction_errors}", flush=True)

                try:
                    tile_coords = self._dz.get_tile_coordinates(level, (col, row))
                    # Use the virtual DeepZoom level, not a hard-coded native
                    # OpenSlide level, to preserve the requested magnification.
                    patch = self._dz.get_tile(level, (col, row)).convert('RGB')

                    # 转为numpy并确保RGB格式
                    patch_array = np.array(patch)
                    if len(patch_array.shape) == 3 and patch_array.shape[2] == 4:
                        patch_array = patch_array[:, :, :3]  # 移除Alpha通道
                    elif len(patch_array.shape) == 2:
                        patch_array = np.stack((patch_array,) * 3, axis=-1)  # 灰度转RGB

                    patch_array = np.ascontiguousarray(patch_array)

                    # ========== 新增：固定物理视野（自适应上采样）==========
                    if self.enable_fov_normalization:
                        # 如果实际读取尺寸 != 目标尺寸，进行resize
                        if patch_array.shape[0] != self.target_patch_size or patch_array.shape[
                            1] != self.target_patch_size:
                            patch_array = cv2.resize(
                                patch_array,
                                (self.target_patch_size, self.target_patch_size),
                                interpolation=cv2.INTER_LINEAR  # 双线性插值（平滑）
                            )
                    # ======================================================

                    patches.append(patch_array)

                    coords.append([tile_coords[0][0], tile_coords[0][1]])

                except Exception as e:
                    extraction_errors += 1
                    if extraction_errors <= 3:  # 只打印前3个错误
                        print(f"  [错误] 提取tile失败 at ({col}, {row}): {e}", flush=True)
                    # 跳过这个有问题的tile
                    continue

            # ========== 保存结果 ==========
            if len(patches) == 0:
                print(f"\n  ⚠️  警告: 所有patches提取都失败了!")
                print(f"  提取错误数: {extraction_errors}")
                continue

            print(f"\n[保存patches] 成功提取 {len(patches)} 个patches")
            if extraction_errors > 0:
                print(f"  提取错误数: {extraction_errors} ({extraction_errors / len(addresses) * 100:.1f}%)")

            # ========== 保存结果 ==========
            if len(patches) == 0:
                print(f"\n  ⚠️  警告: 所有patches提取都失败了!")
                print(f"  提取错误数: {extraction_errors}")
                continue

            print(f"\n[保存patches] 成功提取 {len(patches)} 个patches")
            if extraction_errors > 0:
                print(f"  提取错误数: {extraction_errors} ({extraction_errors / len(addresses) * 100:.1f}%)")

            save_dict = {
                "patches": np.array(patches),
                "coords": np.array(coords),
                "addresses": addresses,
                "information": {
                    "wsi_name": self.slide_name,
                    "magnification": mag_list[mag_idx],
                    "patch_size": self.tile_size,
                    "patch_count": len(addresses)
                }
            }

            with open(pkl_pth, 'wb') as f:
                pickle.dump(save_dict, f)

            print(f"✓ 保存完成: {pkl_pth}")
            print(f"✓ {self.slide_name}: {str(mag_list[mag_idx])} patch数量: {len(addresses)}\n")
            # print(f"save to {pkl_pth}")


class DeepZoomStaticTiler(object):

    def __init__(self, slide_name, slidepath, basename, mag_levels, base_mag, objective, format, tile_size, overlap,
                 limit_bounds, quality, workers, seg_rate=0.625, use_otsu=True, patient_id=None,
                 target_patch_size=None, coords_only=False, flat_slide_layout=False):

        self._slide = open_slide_universal(slidepath)
        self.slide_name = slide_name
        self.patient_id = patient_id or slide_name  # 如果没有提供patient_id，使用slide_name
        self._basename = basename
        self._format = format
        self._tile_size = tile_size
        self._overlap = overlap
        self._mag_levels = mag_levels
        self._base_mag = base_mag
        self._objective = objective
        self._limit_bounds = limit_bounds
        self._dzi_data = {}
        self._target_patch_size = target_patch_size  # 新增：目标输出尺寸
        self._coords_only = coords_only
        self._flat_slide_layout = flat_slide_layout
        self.seg_rate = seg_rate  # ⚠️ 关键修复：必须在使用前定义

        # ========== 多层级MPP检测（容错性强，支持20x和40x混合）==========
        MAG_BASE = None
        mpp = None
        detection_method = None
        
        # 方法1: 尝试读取OpenSlide标准MPP
        try:
            mpp_x = self._slide.properties.get('openslide.mpp-x', None)
            if mpp_x and float(mpp_x) > 0:
                mpp = float(mpp_x)
                detection_method = "openslide.mpp-x"
        except (KeyError, ValueError, TypeError):
            pass
        
        # 方法2: 尝试从TIFF标签计算MPP（XResolution/YResolution）
        if mpp is None or mpp == 0:
            try:
                # TIFF标签：XResolution通常是"像素/厘米"或"像素/英寸"
                x_res = self._slide.properties.get('tiff.XResolution', None)
                res_unit = self._slide.properties.get('tiff.ResolutionUnit', None)
                
                if x_res:
                    x_res = float(x_res)
                    
                    # ========== 关键修复：智能单位判断 ==========
                    # ResolutionUnit: 1=无单位, 2=英寸, 3=厘米
                    # 但很多SVS文件的ResolutionUnit不准确，需要根据数值范围智能判断
                    
                    if res_unit == '3':  # 明确标注为厘米
                        mpp = 10000.0 / x_res
                        detection_method = "tiff.XResolution (cm)"
                    elif res_unit == '2':  # 明确标注为英寸
                        mpp = 25400.0 / x_res
                        detection_method = "tiff.XResolution (inch)"
                    else:
                        # 未知单位或无单位，根据数值范围智能判断
                        # 典型值参考：
                        # - 40x: ~40000 像素/英寸 → MPP=0.25
                        # - 20x: ~20000 像素/英寸 → MPP=0.5
                        # - 如果是像素/厘米：40x约1575 px/cm
                        
                        if x_res > 10000:  # 很可能是像素/英寸
                            mpp = 25400.0 / x_res
                            detection_method = "tiff.XResolution (guessed inch)"
                        elif x_res > 1000:  # 可能是像素/厘米
                            mpp = 10000.0 / x_res
                            detection_method = "tiff.XResolution (guessed cm)"
                        elif x_res > 100:  # 可能是DPI（dots per inch）
                            mpp = 25400.0 / x_res
                            detection_method = "tiff.XResolution (guessed DPI)"
                        else:  # 数值太小，可能是其他单位
                            # 尝试假设是像素/毫米
                            mpp = 1000.0 / x_res
                            detection_method = "tiff.XResolution (guessed mm)"
                    
                    # 二次验证：如果计算出的MPP不合理，尝试其他单位
                    if mpp < 0.1 or mpp > 2.0:
                        # MPP不在合理范围，尝试其他转换
                        if x_res > 1000:
                            # 可能单位搞反了，尝试厘米
                            mpp_alt = 10000.0 / x_res
                            if 0.1 < mpp_alt < 2.0:
                                mpp = mpp_alt
                                detection_method = "tiff.XResolution (auto-corrected to cm)"
            except (KeyError, ValueError, TypeError, ZeroDivisionError):
                pass
        
        # 方法3: 尝试从Aperio ImageDescription解析
        if mpp is None or mpp == 0:
            try:
                img_desc = self._slide.properties.get('aperio.ImageDescription', None)
                if img_desc:
                    # Aperio格式: "... |MPP = 0.2500| ..."
                    import re
                    match = re.search(r'MPP\s*=\s*([\d.]+)', img_desc)
                    if match:
                        mpp = float(match.group(1))
                        detection_method = "aperio.ImageDescription"
            except (KeyError, ValueError, TypeError):
                pass
        
        # 方法4: 降级策略 - 使用配置文件中的base_mag推算默认MPP
        if mpp is None or mpp == 0:
            print(f"[警告] ⚠️  {slide_name}: 无法从SVS文件读取MPP元数据")
            print(f"[警告] ⚠️  使用配置文件base_mag={base_mag}x作为默认倍率")
            mpp = 10.0 / base_mag  # 40x → 0.25, 20x → 0.5
            detection_method = f"fallback (config base_mag={base_mag}x)"
            MAG_BASE = int(base_mag)
        
        # 根据MPP自动判断扫描倍率
        if MAG_BASE is None:
            if 0.35 > mpp > 0.15:
                MAG_BASE = 40
            elif mpp >= 0.35:
                MAG_BASE = 20
            else:
                MAG_BASE = 80
        
        self.MAG_BASE = MAG_BASE
        print(f"[倍率检测] {slide_name}:")
        print(f"  - 检测方法: {detection_method}")
        print(f"  - MPP: {mpp:.4f} μm/pixel")
        print(f"  - 扫描倍率: {MAG_BASE}x")
        
        # 合理性检查
        if mpp < 0.1 or mpp > 2.0:
            print(f"[警告] ⚠️  MPP值超出正常范围 (0.1-2.0): {mpp:.4f}")
            print(f"[警告] ⚠️  如果提取结果异常，请检查SVS文件或手动设置base_mag")
        
        # ========== 固定物理视野：自适应调整tile_size ==========
        if target_patch_size is not None:
            # 计算实际应该读取的尺寸（保证物理面积一致）
            # 例如：目标40x/512px，遇到20x时应读取256px
            scale_factor = MAG_BASE / base_mag
            adjusted_tile_size = int(tile_size * scale_factor)
            
            print(f"[固定物理视野] 自适应调整:")
            print(f"  - 配置倍率: {base_mag}x, 实际倍率: {MAG_BASE}x")
            print(f"  - 配置tile_size: {tile_size}, 调整后: {adjusted_tile_size}")
            print(f"  - 最终输出: {target_patch_size}x{target_patch_size} (统一)")
            
            self._tile_size = adjusted_tile_size
        # ======================================================

        self.level_dim = self._slide.level_dimensions

        # ========== 前列腺癌优化：组织分割参数 ==========
        print(f"\n[组织分割] 开始对 {slide_name} 进行组织分割...")
        print(f"  分割倍率: {seg_rate}x")
        print(f"  分割方法: {'OTSU' if use_otsu else 'TRIANGLE (前列腺穿刺推荐)'}")

        seg_params = {'mthresh': 7, 'close': 4, 'use_otsu': use_otsu, 'keep_ids': [], 'exclude_ids': [],
                      'seg_rate': self.seg_rate}

        # 前列腺穿刺条带优化：Triangle算法允许更多空洞（脂肪间隙）
        if use_otsu:
            max_n_holes_num = 16
        else:
            max_n_holes_num = 96  # Triangle对细长组织更宽容

        filter_params = {'a_t': 8.0, 'a_h': 0.5, 'max_n_holes': max_n_holes_num}
        self.segmentTissue(**seg_params, filter_params=filter_params)

        print(f"✓ 组织分割完成: 检测到 {len(self.contours_tissue)} 个组织轮廓")

        draw_contours(self, f"{self._basename}/masks/{self.patient_id}", self.slide_name)
        print(f"✓ Mask图像已保存\n")

    def run(self):
        # print('run DeepZoomStaticTiler')
        self._run_image()

    def _run_image(self):
        """Run a single image from self._slide."""
        image = self._slide
        basename = self._basename
        dz = DeepZoomGenerator(image, self._tile_size, self._overlap,
                               limit_bounds=self._limit_bounds)
        # print('每层尺寸大小:', dz.level_dimensions)
        ## 这边的size是PIL格式，是width, height 宽高格式 与numpy相反

        MAG_BASE = self.MAG_BASE
        first_level = int(math.log2(float(MAG_BASE) / self._base_mag))  # raw / input, 40/20=2, 40/40=0 放大倍率，2的几次方
        # print('first_level',first_level)
        target_levels = [i + first_level for i in self._mag_levels]  # levels start from 0
        # print(target_levels)
        target_levels.reverse()
        # print('target_levels',target_levels)

        tiler = DeepZoomImageTiler(self._slide, self.slide_name, dz, basename, target_levels, MAG_BASE, self._format,
                                   self.contours_tissue, self.holes_tissue, self.seg_rate, self._tile_size,
                                   patient_id=self.patient_id, target_patch_size=self._target_patch_size,
                                   coords_only=self._coords_only,
                                   flat_slide_layout=self._flat_slide_layout)
        tiler.run()

    ### 得到wsi组织部分勾画
    def segmentTissue(self, sthresh_up=255, mthresh=7, close=0, use_otsu=True, seg_rate=0.625,  # 切割去背景用的倍率
                      filter_params={'a_t': 100}, ref_patch_size=512, exclude_ids=[], keep_ids=[],
                      ):
        """
            Segment the tissue via HSV -> Median thresholding -> Binary threshold
        """

        def _filter_contours(contours, hierarchy, filter_params):
            """
                Filter contours by: area.
            """
            filtered = []

            # find indices of foreground contours (parent == -1)
            hierarchy_1 = np.flatnonzero(hierarchy[:, 1] == -1)
            all_holes = []

            # loop through foreground contour indices
            for cont_idx in hierarchy_1:
                # actual contour
                cont = contours[cont_idx]
                # indices of holes contained in this contour (children of parent contour)
                holes = np.flatnonzero(hierarchy[:, 1] == cont_idx)
                # take contour area (includes holes)
                a = cv2.contourArea(cont)
                # calculate the contour area of each hole
                hole_areas = [cv2.contourArea(contours[hole_idx]) for hole_idx in holes]
                # actual area of foreground contour region
                a = a - np.array(hole_areas).sum()
                if a == 0: continue
                if tuple((filter_params['a_t'],)) < tuple((a,)):
                    filtered.append(cont_idx)
                    all_holes.append(holes)

            foreground_contours = [contours[cont_idx] for cont_idx in filtered]

            ### 三角法去可能的黑边 不是三角法也可以用用
            # if not args.use_otsu:
            #     print('TRIANGLE process')
            foreground_contours_fin = []
            for foreground in foreground_contours:
                x, y, w, h = cv2.boundingRect(foreground)
                flt = 5  # 五倍长款比
                if w / h > flt or h / w > flt:
                    print(x, y, w, h)
                    print(w / h, h / w)
                    print('black tile')
                    continue
                foreground_contours_fin.append(foreground)
            foreground_contours = foreground_contours_fin

            hole_contours = []
            for hole_ids in all_holes:
                unfiltered_holes = [contours[idx] for idx in hole_ids]
                unfilered_holes = sorted(unfiltered_holes, key=cv2.contourArea, reverse=True)
                # take max_n_holes largest holes by area
                unfilered_holes = unfilered_holes[:filter_params['max_n_holes']]
                filtered_holes = []

                # filter these holes
                for hole in unfilered_holes:
                    if cv2.contourArea(hole) > filter_params['a_h']:  # 勾画区域面积
                        filtered_holes.append(hole)
                hole_contours.append(filtered_holes)
            return foreground_contours, hole_contours

        self.seg_rate = seg_rate
        # print(self.MAG_BASE)
        # print(seg_rate)
        downsample_rate = float(self.MAG_BASE) / seg_rate
        # print('downsample_rate',downsample_rate)
        self.seg_downsample_rate = downsample_rate

        dsp_level = int(math.log2(float(self.MAG_BASE) / seg_rate))
        # print('dsp_level',dsp_level)

        data_gen = DeepZoomGenerator(self._slide, tile_size=224, overlap=0, limit_bounds=False)
        k = list(data_gen.level_dimensions)
        # print('每层尺寸大小:', data_gen.level_dimensions)
        # print(self._slide.level_dimensions)
        size = list(k[-dsp_level - 1])
        size.reverse()  # 宽高->高宽 numpy要高宽
        # print('seg size',size)

        seg_level = self._slide.get_best_level_for_downsample(downsample_rate)

        print(f"  [分割参数] 下采样率={downsample_rate:.2f}, Level={seg_level}, 目标尺寸={size}")

        # ========== SVS优化：移除SDPC相关的Alpha通道处理 ==========
        # SVS格式的read_region通常返回标准RGB或RGBA，无需复杂的异常处理
        img_pil = self._slide.read_region((0, 0), seg_level, self.level_dim[seg_level])
        img = np.array(img_pil)

        # 确保是RGB（3通道）
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]  # 移除Alpha通道
        elif len(img.shape) == 2:
            img = np.stack((img,) * 3, axis=-1)  # 灰度转RGB

        if list(img.shape[:2]) != size:
            k = copy.deepcopy(size)
            k.reverse()  # cv2.resize接受(宽,高)
            img = cv2.resize(img, k)

        self.org_img = img

        print(f"  [HSV转换] 图像尺寸={img.shape}")
        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)  # Convert to HSV space
        img_med = cv2.medianBlur(img_hsv[:, :, 1], mthresh)  # Apply median blurring

        # Thresholding
        if use_otsu:
            _, img_otsu = cv2.threshold(img_med, 0, sthresh_up, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
        else:
            _, img_otsu = cv2.threshold(img_med, 0, sthresh_up, cv2.THRESH_TRIANGLE + cv2.THRESH_BINARY)  # 三角法

        # Morphological closing
        if close > 0:
            kernel = np.ones((close, close), np.uint8)
            img_otsu = cv2.morphologyEx(img_otsu, cv2.MORPH_CLOSE, kernel)
        self.img_otsu = img_otsu

        print(f"  [二值化] 前景像素比例={img_otsu.mean() / 255:.3f}")

        # scale = self.level_downsamples[seg_level]  # 倍率
        scale = (downsample_rate, downsample_rate)
        scaled_ref_patch_area = int(ref_patch_size ** 2 / (scale[0] * scale[1]))
        # print('scaled_ref_patch_area',scaled_ref_patch_area)
        # print(ref_patch_size,scale)
        filter_params = filter_params.copy()
        filter_params['a_t'] = filter_params['a_t'] * scaled_ref_patch_area
        filter_params['a_h'] = filter_params['a_h'] * scaled_ref_patch_area

        # Find and filter contours
        print(f"  [轮廓检测] 开始查找轮廓...")
        contours, hierarchy = cv2.findContours(img_otsu, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)  # Find contours
        print(f"  [轮廓检测] 原始轮廓数={len(contours)}")

        hierarchy = np.squeeze(hierarchy, axis=(0,))[:, 2:]
        # if filter_params:
        foreground_contours, hole_contours = _filter_contours(contours, hierarchy,
                                                              filter_params)  # Necessary for filtering out artifacts

        print(f"  [轮廓过滤] 过滤后前景轮廓数={len(foreground_contours)}, 空洞轮廓组数={len(hole_contours)}")

        ### 放大回scale(1)倍
        # self.contours_tissue = self.scaleContourDim(foreground_contours, scale)
        # self.holes_tissue = self.scaleHolesDim(hole_contours, scale)

        self.contours_tissue = foreground_contours
        self.holes_tissue = hole_contours

        # exclude_ids = [0,7,9]
        # if len(keep_ids) > 0:
        #     contour_ids = set(keep_ids) - set(exclude_ids)
        # else:
        #     contour_ids = set(np.arange(len(self.contours_tissue))) - set(exclude_ids)
        # self.contours_tissue = [self.contours_tissue[i] for i in contour_ids]  # 大组织轮廓
        # self.holes_tissue = [self.holes_tissue[i] for i in contour_ids]  # 内部空组织轮廓


def run_pool(inn):
    slide_name, c_slide, out_base, levels, base_mag, objective, format, \
        tile_size, overlap, limit_bounds, quality, workers, seg_rate, use_otsu, patient_id, target_patch_size, \
        coords_only, flat_slide_layout = inn
    try:
        print(f'\n{"=" * 80}', flush=True)
        print(f'[Processing] Slide: {slide_name}', flush=True)
        print(f'[Processing] Patient ID: {patient_id}', flush=True)
        print(f'[Processing] Path: {c_slide}', flush=True)
        print(f'{"=" * 80}\n', flush=True)

        StaticTiler = DeepZoomStaticTiler(slide_name, c_slide, out_base, levels, base_mag, objective, format,
                                          tile_size, overlap, limit_bounds, quality, workers, seg_rate, use_otsu,
                                          patient_id=patient_id, target_patch_size=target_patch_size,
                                          coords_only=coords_only,
                                          flat_slide_layout=flat_slide_layout)
        StaticTiler.run()

        print(f'\n[SUCCESS] ✓ {slide_name} completed successfully\n', flush=True)
        return {'status': 'success', 'slide': slide_name, 'path': c_slide}
    except ValueError as e:
        # 这是我们主动跳过的文件（缺少mpp元数据）
        if "Missing mpp metadata" in str(e):
            print(f'\n[SKIPPED] {slide_name}: Missing MPP metadata\n', flush=True)
            return {'status': 'skipped', 'slide': slide_name, 'reason': 'no_mpp', 'path': c_slide}
        else:
            print(f'\n[ERROR] ValueError in {slide_name}: {str(e)}\n', flush=True)
            return {'status': 'error', 'slide': slide_name, 'error': str(e), 'path': c_slide}
    except Exception as e:
        import traceback
        print(f'\n{"=" * 80}', flush=True)
        print(f'[ERROR] ❌ Processing {slide_name} FAILED', flush=True)
        print(f'{"=" * 80}', flush=True)
        print(f'Slide path: {c_slide}', flush=True)
        print(f'Error type: {type(e).__name__}', flush=True)
        print(f'Error message: {str(e)}', flush=True)
        print(f'\nFull traceback:', flush=True)
        traceback.print_exc()
        print(f'{"=" * 80}\n', flush=True)
        return {'status': 'error', 'slide': slide_name, 'error': str(e), 'path': c_slide}


Image.MAX_IMAGE_PIXELS = None
parser = argparse.ArgumentParser(description='Patch extraction for WSI')
parser.add_argument('--yml_opt_path', type=str, default='triangle_PDAC_40x_224')

global args
args = parser.parse_args()

if __name__ == '__main__':

    if '/configs/' not in args.yml_opt_path:
        args.yml_opt_path = os.path.join("./configs/a_get_patch_configs/", args.yml_opt_path)
    if '.yml' not in args.yml_opt_path:
        args.yml_opt_path = f"{args.yml_opt_path}.yml"

    with open(args.yml_opt_path, mode='r') as f:
        loader, _ = ordered_yaml()
        config = yaml.load(f, loader)
        print(f"Loaded configs from {args.yml_opt_path}")

    args = Namespace(**config)
    levels = tuple(args.magnifications)
    print('levels:', tuple(levels))

    args.dataset = f"{args.dataset}_{str(args.tile_size)}"

    path_base = os.path.normpath(args.path_base)
    out_base = os.path.normpath(args.out_base)
    # out_base = f"{out_base}/{args.dataset}/"
    if args.use_otsu:
        out_base = os.path.join(out_base, "OTSU", args.dataset)
    else:
        out_base = os.path.join(out_base, "TRIANGLE", args.dataset)

    # shutil.rmtree(out_base,ignore_errors=True)

    all_slides = []
    for root, _, files in os.walk(path_base):
        for file in files:
            # SVS优化：只搜索SVS文件（移除SDPC支持）
            if file.lower().endswith(('.svs', '.ndpi', '.tiff', '.tif')):
                all_slides.append(os.path.join(root, file))
    all_slides.sort()

    # ⚠️ 新增：支持限制处理的样本数量（用于快速验证）
    max_slides = getattr(args, 'max_slides', None)
    random_sample = getattr(args, 'random_sample', False)
    if max_slides is not None and max_slides > 0 and max_slides < len(all_slides):
        print(f'\n⚠️ 限制模式：只处理 {max_slides}/{len(all_slides)} 个样本')
        if random_sample:
            import random

            random.seed(42)  # 固定随机种子保证可重现
            all_slides = random.sample(all_slides, max_slides)
            print(f'  - 采样方式: 随机采样')
        else:
            all_slides = all_slides[:max_slides]
            print(f'  - 采样方式: 按顺序取前{max_slides}个')
        all_slides.sort()

    print('path_base', path_base)
    print('out_base', out_base)
    print('all_slides', len(all_slides))

    in_list = []

    # 读取配置中的target_patch_size（固定物理视野功能）
    target_patch_size = getattr(args, 'target_patch_size', None)
    coords_only = bool(getattr(args, 'coords_only', False))
    flat_slide_layout = bool(getattr(args, 'flat_slide_layout', False))
    if target_patch_size:
        print(f'\n[固定物理视野] 启用自适应提取模式')
        print(f'  - 目标输出尺寸: {target_patch_size}x{target_patch_size}')
        print(f'  - 20x切片: 读取{int(args.tile_size * 20 / args.base_mag)}px → 上采样到{target_patch_size}px')
        print(f'  - 40x切片: 读取{int(args.tile_size * 40 / args.base_mag)}px → 上采样到{target_patch_size}px')
        print(f'  - 保证所有patch代表相同的物理面积\n')

    for idx, c_slide in enumerate(all_slides):
        # 获取完整的文件名（不含扩展名）作为slide_name
        slide_basename = os.path.basename(c_slide)
        slide_name = os.path.splitext(slide_basename)[0]

        # 确保扩展名移除是大小写不敏感的（双重保险）
        for ext in ['.svs', '.ndpi', '.tiff', '.tif', '.SVS', '.NDPI', '.TIFF', '.TIF']:
            if slide_name.endswith(ext):
                slide_name = slide_name[:-len(ext)]
                break

        # Infer the patient identifier from the slide directory.
        path_parts = c_slide.replace('\\', '/').split('/')
        patient_id = None

        # 尝试多种路径模式
        for i, part in enumerate(path_parts):
            if part.lower() in ['svs', 'path', 'slides'] and i > 0:
                patient_id = path_parts[i - 1]
                break

        # 如果没找到，使用slide_name作为patient_id
        if not patient_id:
            patient_id = slide_name

        # 打印文件映射关系（用于调试）
        if idx < 5:  # 只打印前5个
            print(f'[Mapping] File: {slide_basename} → Slide: {slide_name} → Patient: {patient_id}', flush=True)

        in_list.append(
            (slide_name, c_slide, out_base, levels, args.base_mag, args.objective, args.format, args.tile_size,
             args.overlap, False, args.quality, args.workers, 0.625, args.use_otsu, patient_id, target_patch_size,
             coords_only, flat_slide_layout))
    print('len(in_list)', len(in_list))

    # for x in in_list:
    #     run_pool(x)

    pool = Pool(args.workers)  # 并行线程数量
    results = pool.map(run_pool, in_list)  # run_pool：并行函数  in_list：输入list
    pool.close()
    pool.join()

    # 统计处理结果
    success_count = sum(1 for r in results if r and r['status'] == 'success')
    skipped_count = sum(1 for r in results if r and r['status'] == 'skipped')
    error_count = sum(1 for r in results if r and r['status'] == 'error')

    print('\n' + '=' * 60)
    print('补丁提取完成统计:')
    print('=' * 60)
    print(f'总文件数: {len(in_list)}')
    print(f'成功处理: {success_count} ({success_count / len(in_list) * 100:.1f}%)')
    print(f'跳过(无mpp): {skipped_count} ({skipped_count / len(in_list) * 100:.1f}%)')
    print(f'错误: {error_count} ({error_count / len(in_list) * 100:.1f}%)')
    print('=' * 60)

    # 列出被跳过的文件
    if skipped_count > 0:
        skipped_files = [r['slide'] for r in results if r and r['status'] == 'skipped']
        print(f'\n跳过的文件列表 (共{skipped_count}个，缺少mpp元数据):')
        for sf in skipped_files:
            print(f'  - {sf}')

    # 列出错误的文件（详细信息）
    if error_count > 0:
        error_files = [(r['slide'], r.get('error', 'Unknown'), r.get('path', 'Unknown'))
                       for r in results if r and r['status'] == 'error']
        print(f'\n错误的文件列表 (共{error_count}个):')
        for slide_name, error_msg, slide_path in error_files[:10]:  # 只显示前10个
            print(f'  - {slide_name}')
            print(f'    Path: {slide_path}')
            print(f'    Error: {error_msg[:100]}...' if len(error_msg) > 100 else f'    Error: {error_msg}')
        if error_count > 10:
            print(f'  ... and {error_count - 10} more errors')

    print('\nDone', flush=True)
