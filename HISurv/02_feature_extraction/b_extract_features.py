import glob
import os
import shutil
import torch
import torch.nn as nn
from math import floor
import random
import numpy as np
import pdb
import time
from torch.utils.data import Dataset, DataLoader
import argparse
from patch_runtime import get_model, ordered_yaml
from utils.file_utils import save_hdf5
from PIL import Image
import h5py
import openslide
import pickle
from torchvision import transforms
import yaml
from argparse import Namespace
from openslide.deepzoom import DeepZoomGenerator
import gc

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class FastWSIDataset(Dataset):
    """快速批处理WSI补丁数据集"""
    def __init__(self, slide, coords, addresses, deepzoom_level, patch_size, transform=None):
        self.slide = slide
        self.coords = coords
        self.addresses = addresses
        self.deepzoom_level = int(deepzoom_level)
        self.patch_size = patch_size
        self.transform = transform
        self.dz = DeepZoomGenerator(slide, tile_size=patch_size, overlap=0, limit_bounds=False)
    
    def __len__(self):
        return len(self.coords)
    
    def __getitem__(self, idx):
        x, y = int(self.coords[idx][0]), int(self.coords[idx][1])
        try:
            col, row = (int(v) for v in self.addresses[idx])
            tile_location = self.dz.get_tile_coordinates(self.deepzoom_level, (col, row))[0]
            if tuple(tile_location) != (x, y):
                raise ValueError(
                    f"DeepZoom/address mismatch at {idx}: {tile_location} != {(x, y)}"
                )
            img = self.dz.get_tile(self.deepzoom_level, (col, row)).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Failed to read DeepZoom tile {idx}: {e}") from e
        
        if self.transform:
            img = self.transform(img)
        
        # Preserve explicit Level-0 top-left coordinates. Pairwise spatial
        # relationships remain exact and no native-pyramid assumption leaks in.
        return img, np.array([x, y], dtype=np.float32)


def compute_w_loader(slide, address_pth, output_path, model, args,
                     batch_size=8, verbose=0, print_every=20, num_workers_num=4, patch_size_in_file=256):
    """
    为单个WSI计算特征。支持两阶段处理：
    - Stage1: 从原始补丁提取ViT256 token特征
    - Stage2: 从微环境超补丁提取ViT4k特征
    """
    stage = getattr(args, 'stage', 'vit256')
    
    if stage == 'vit256':
        return compute_vit256_features(slide, address_pth, output_path, model, args, batch_size, verbose, print_every, num_workers_num, patch_size_in_file)
    elif stage == 'vit4k':
        return compute_vit4k_features(address_pth, output_path, model, args, batch_size, verbose, print_every, num_workers_num)
    else:
        raise ValueError(f"Unknown stage: {stage}")


def compute_vit256_features(slide, address_pth, output_path, model, args, batch_size, verbose, print_every, num_workers_num, patch_size_in_file):
    """Stage1: 从补丁提取ViT256 token特征（使用批处理加速）"""
    try:
        with open(address_pth, 'rb') as f:
            address_dict = pickle.load(f)
    except Exception as e:
        print(f"无法加载补丁文件: {address_pth}, 错误: {e}")
        return

    # 从pkl文件读取坐标地址
    # ✅ 新方法使用'coords'字段（Level-0像素坐标）
    # New extraction files use explicit Level-0 ``coords``. Legacy ``address``
    # payloads are often DeepZoom (column, row) grid indices, so accepting them
    # silently can crop the wrong WSI region.
    if 'coords' in address_dict:
        coords = address_dict['coords']
    elif 'address' in address_dict and getattr(args, 'allow_legacy_level0_address', False):
        coords = address_dict['address']
    else:
        raise KeyError(
            "Address payload lacks explicit Level-0 'coords'. "
            f"Legacy grid-index 'address' is unsafe; keys={list(address_dict)}"
        )
    if 'addresses' not in address_dict:
        raise KeyError("Coordinate payload lacks DeepZoom grid 'addresses'")
    addresses = np.asarray(address_dict['addresses'])
    deepzoom_level = address_dict.get('information', {}).get('DeepZoomGenerator_idx')
    if deepzoom_level is None:
        raise KeyError("Coordinate payload lacks information.DeepZoomGenerator_idx")
    if len(addresses) != len(coords):
        raise ValueError(f"Address/coordinate length mismatch: {len(addresses)} != {len(coords)}")
    
    # 检查是否提取token特征（用于聚类）
    # ✅ UNI模型只输出CLS token，不需要提取所有token
    if 'uni' in args.model_name:
        extract_tokens = False  # UNI固定使用CLS特征
        print(f"Stage 1 - UNI Feature Extraction: {len(coords)} patches → 1×1024 per patch")
    else:
        extract_tokens = getattr(args, 'extract_tokens', True)
        if extract_tokens:
            print(f"Stage 1 - Extracting TOKEN features from {len(coords)} patches (256 tokens per patch)")
        else:
            print(f"Stage 1 - Extracting CLS features from {len(coords)} patches")
    
    # 从配置文件获取模型输入尺寸（默认使用patch_size_in_file）
    model_input_size = getattr(args, 'img_size', patch_size_in_file)
    read_size = patch_size_in_file
    
    # 创建预处理transform
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if read_size != model_input_size:
        trnsfrms = transforms.Compose([
            transforms.Resize((model_input_size, model_input_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        print(f"⚠️ Resizing: {read_size}x{read_size} -> {model_input_size}x{model_input_size}")
    else:
        trnsfrms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        print(f"✓ Using native {model_input_size}x{model_input_size} patches (no resize)")
    
    # 使用DataLoader批处理
    dataset = FastWSIDataset(
        slide=slide,
        coords=coords,
        addresses=addresses,
        deepzoom_level=deepzoom_level,
        patch_size=read_size,
        transform=trnsfrms,
    )
    
    kwargs = {'num_workers': num_workers_num, 'pin_memory': True} if device.type == "cuda" else {}
    loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, **kwargs)
    
    if extract_tokens:
        # Token特征提取模式：用于第一次聚类
        all_token_features = []
        all_token_coords = []
        all_patch_indices = []
        patch_coords_list = []
        
        patch_size = 16  # ViT patch size (每个token对应16×16像素)
        tokens_per_side = model_input_size // patch_size  # 256/16 = 16
        
        # 批量处理
        with torch.no_grad():
            for batch_idx, (batch_data, batch_patch_coords) in enumerate(loader):
                batch_data = batch_data.to(device)
                
                # 提取token特征: [batch_size, 256, 384]
                batch_tokens = model(batch_data)
                batch_tokens_np = batch_tokens.cpu().numpy()  # [batch_size, 256, 384]
                
                # 处理批次中的每个patch
                for i in range(len(batch_tokens_np)):
                    patch_token_features = batch_tokens_np[i]  # [256, 384]
                    patch_center_coord = batch_patch_coords[i].numpy()  # patch中心坐标
                    
                    # 从中心坐标恢复左上角坐标
                    patch_x = patch_center_coord[0] - model_input_size // 2
                    patch_y = patch_center_coord[1] - model_input_size // 2
                    
                    current_patch_idx = len(patch_coords_list)
                    patch_coords_list.append([patch_x + model_input_size // 2, 
                                             patch_y + model_input_size // 2])
                    
                    # 为每个token生成坐标和索引
                    for row in range(tokens_per_side):
                        for col in range(tokens_per_side):
                            token_idx = row * tokens_per_side + col
                            token_feature = patch_token_features[token_idx]
                            
                            # Token中心坐标（在WSI坐标系中）
                            token_x = patch_x + col * patch_size + patch_size // 2
                            token_y = patch_y + row * patch_size + patch_size // 2
                            
                            all_token_features.append(token_feature)
                            all_token_coords.append([token_x, token_y])
                            all_patch_indices.append(current_patch_idx)
                
                if verbose > 0 and (batch_idx + 1) % print_every == 0:
                    processed = min((batch_idx + 1) * batch_size, len(coords))
                    print(f"Processed {processed}/{len(coords)} patches [{100*processed/len(coords):.1f}%]")
        
        # 转换为numpy数组
        all_token_features = np.array(all_token_features)  # [M, 384]
        all_token_coords = np.array(all_token_coords)      # [M, 2]
        all_patch_indices = np.array(all_patch_indices)    # [M]
        patch_coords_array = np.array(patch_coords_list)   # [N, 2]
        
        # 保存token特征（格式匹配c_clustering_stage1.py的输入）
        asset_dict = {
            'token_features': all_token_features,    # [M, 384] M = N×256
            'token_coords': all_token_coords,        # [M, 2]
            'patch_indices': all_patch_indices,      # [M] 每个token属于哪个patch
            'patch_coords': patch_coords_array,      # [N, 2] patch坐标
            'information': address_dict.get('information', {})
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(asset_dict, f)
        print(f"Stage 1 complete: {len(all_token_features)} token features from {len(patch_coords_array)} patches saved")
        print(f"  → {len(patch_coords_array)} patches × 256 tokens = {len(all_token_features)} total tokens")
        
    else:
        # CLS特征提取模式：传统方式
        all_features = []
        all_coords = []
        use_amp = bool(getattr(args, 'amp', False)) and device.type == 'cuda'
        amp_dtype_name = str(getattr(args, 'amp_dtype', 'float16')).lower()
        amp_dtype = torch.bfloat16 if amp_dtype_name == 'bfloat16' else torch.float16
        
        with torch.inference_mode():
            for batch_idx, (batch_data, batch_coords) in enumerate(loader):
                batch_data = batch_data.to(device)
                
                # 提取特征
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    features = model(batch_data)  # [batch_size, feature_dim]
                # Persist float32 for downstream numerical consistency even
                # when inference uses Tensor Core mixed precision.
                all_features.append(features.float().cpu().numpy())
                all_coords.append(batch_coords.numpy())
                
                if verbose > 0 and (batch_idx + 1) % print_every == 0:
                    processed = min((batch_idx + 1) * batch_size, len(coords))
                    print(f"Processed {processed}/{len(coords)} patches [{100*processed/len(coords):.1f}%]")
        
        # 合并所有批次的结果
        all_features = np.concatenate(all_features, axis=0)
        all_coords = np.concatenate(all_coords, axis=0)
        
        # 保存特征
        information = dict(address_dict.get('information', {}))
        information.update({
            'feature_inference_amp': use_amp,
            'feature_inference_amp_dtype': amp_dtype_name if use_amp else None,
            'feature_storage_dtype': 'float32',
        })
        asset_dict = {
            'features': all_features,      # [N, 384]
            'coords': all_coords,          # [N, 2]
            'information': information
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(asset_dict, f)
        print(f"Stage 1 complete: {len(all_features)} features saved to {output_path}")


def compute_vit4k_features(superpatch_path, output_path, model, args, batch_size, verbose, print_every, num_workers_num):
    """Stage2: 从微环境超补丁提取ViT4k特征（纯特征提取，不包含聚类）"""
    try:
        with open(superpatch_path, 'rb') as f:
            superpatch_dict = pickle.load(f)
    except Exception as e:
        print(f"无法加载超补丁文件: {superpatch_path}, 错误: {e}")
        return
    
    superpatch_features = superpatch_dict['superpatch_features']  # [M, 384]
    superpatch_coords = superpatch_dict['superpatch_coords']      # [M, 2]
    
    print(f"Stage 2 - Extracting ViT4k features from {len(superpatch_features)} superpatches")
    
    all_vit4k_features = []
    
    # 分批处理超补丁特征
    for i in range(0, len(superpatch_features), batch_size):
        batch_features = superpatch_features[i:i+batch_size]
        batch_tensor = torch.tensor(batch_features, dtype=torch.float32).to(device)
        
        with torch.no_grad():
            # ViT4k提取特征
            vit4k_features = model(batch_tensor)  # [batch_size, output_dim]
            vit4k_features_np = vit4k_features.cpu().numpy()
            all_vit4k_features.append(vit4k_features_np)
        
        if verbose > 0 and (i // batch_size) % print_every == 0:
            print(f"Processed {i}/{len(superpatch_features)} superpatches")
    
    # 合并所有批次
    all_vit4k_features = np.concatenate(all_vit4k_features, axis=0)
    
    # 保存ViT4k特征
    asset_dict = {
        'vit4k_features': all_vit4k_features,      # [M, vit4k_dim]
        'superpatch_coords': superpatch_coords,     # [M, 2]
        'information': superpatch_dict.get('information', {})
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(asset_dict, f)
    print(f"Stage 2 complete: {len(all_vit4k_features)} ViT4k features saved to {output_path}")


def main(args):
    """主执行函数"""
    print('Pyramid rates:', tuple(args.pyramid_rates))

    # 构建输出目录路径
    args.out_feat_dir = f"{args.out_feat_dir}/feature_{args.dataset_name}_{args.tile_size}_{args.model_name}_dim_{args.out_dim}"
    # 构建地址文件目录路径
    args.address_dir = f"{args.address_dir}/{args.threshold_type}/{args.dataset_name}_{args.tile_size}/patches"

    # 确保WSI目录存在
    if isinstance(args.wsi_dir, list):
        for x in args.wsi_dir:
            if os.path.exists(x):
                args.wsi_dir = x
                break
    print('WSI directory:', args.wsi_dir)

    # 配置GPU
    gpu_ids = args.gpu_ids
    print('Using GPU IDs:', gpu_ids)
    if isinstance(gpu_ids, list):
        torch.cuda.set_device(gpu_ids[0])
    else:
        torch.cuda.set_device(gpu_ids)
        gpu_ids = [gpu_ids]

    # --- 核心修改：模型加载完全交给 get_model 函数 ---
    print('Loading model:', args.model_name)
    # get_model 内部会根据 args.model_name 创建模型并加载相应的权重
    model = get_model(args, use_liner_projection=False)

    print('Model loaded successfully.')
    # print_network(model) # 如果需要，可以取消注释以查看模型结构

    model.to(device)
    if len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)

    model.eval()

    # 开始处理流程
    print('Number of workers:', args.num_workers_num)
    wsi_list = sorted(os.listdir(args.address_dir))
    total = len(wsi_list)
    print(f"Found {total} WSIs to process from {args.address_dir}")

    problem_wsi = []
    for i, slide_folder_name in enumerate(wsi_list):
        start_time_wsi = time.time()
        print(f"\n--- Processing WSI {i + 1}/{total}: {slide_folder_name} ---", flush=True)

        os.makedirs(os.path.join(args.out_feat_dir, slide_folder_name), exist_ok=True)

        # 查找对应的WSI原始文件
        slide_file_paths = glob.glob(os.path.join(args.wsi_dir, f"{slide_folder_name}.*"))
        if not slide_file_paths:
            print(f"Warning: WSI file for '{slide_folder_name}' not found in {args.wsi_dir}. Skipping.")
            continue
        slide_file_path = slide_file_paths[0]

        # 打开WSI文件
        try:
            wsi = openslide.open_slide(slide_file_path)
        except Exception as e:
            print(f"Error opening WSI file {slide_file_path}: {e}")
            problem_wsi.append(slide_folder_name)
            continue

        # 遍历不同的处理倍率
        for rate in args.pyramid_rates:
            rate_str = str(rate).rstrip('0').rstrip('.') if '.' in str(rate) else str(rate)
            print(f"Processing at rate: {rate_str}x")

            # 检查输出文件是否已存在
            output_path = os.path.join(args.out_feat_dir, slide_folder_name, f"{rate_str}x.pkl")
            if not args.no_auto_skip and os.path.exists(output_path):
                print(f"Output file already exists, skipping: {output_path}", flush=True)
                continue

            address_path = os.path.join(args.address_dir, slide_folder_name, f"{rate_str}x.pkl")
            if not os.path.exists(address_path):
                print(f"Warning: Address file not found, skipping: {address_path}")
                continue

            try:
                # ✅ patch_size_in_file: 从WSI读取的patch大小（固定256，因为coords对应256×256区域）
                # ✅ args.img_size: 模型输入大小（UNI=224, 在transform中resize）
                patch_size_from_wsi = 256  # 从20x层级读取256×256的patch
                
                compute_w_loader(wsi, address_path, output_path,
                                 model=model, args=args, batch_size=args.batch_size, verbose=1,
                                 num_workers_num=args.num_workers_num,
                                 patch_size_in_file=patch_size_from_wsi)
            except Exception as e:
                print(f"An error occurred while processing {slide_folder_name} at {rate_str}x: {e}")
                problem_wsi.append(slide_folder_name)

        wsi.close()
        elapsed_time_wsi = time.time() - start_time_wsi
        print(f"Finished processing {slide_folder_name}. Time taken: {elapsed_time_wsi:.2f}s", flush=True)

    # 打印并保存有问题的文件列表
    problem_wsi = sorted(list(set(problem_wsi)))
    print("\n--- Summary ---")
    if problem_wsi:
        print("WSIs with processing issues:", problem_wsi)
        with open('problem_wsi_features.pkl', 'wb') as f:
            pickle.dump(problem_wsi, f)
    else:
        print("All WSIs processed without critical errors.")

    print('Done.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Feature Extraction from Patches')
    parser.add_argument('--yml_opt_path', type=str, default='TCGA_PAAD_vit4k_dino_256_192',
                        help='Path to the YAML config file.')
    cli_args = parser.parse_args()

    # 加载和处理配置
    yml_path = cli_args.yml_opt_path
    if '/configs/' not in yml_path:
        yml_path = f"./configs/b_feature_configs/{yml_path}"
    if not yml_path.endswith('.yml'):
        yml_path = f"{yml_path}.yml"

    try:
        with open(yml_path, 'r') as f:
            loader, _ = ordered_yaml()
            config = yaml.load(f, loader)
            print(f"Loaded configs from {yml_path}")
    except FileNotFoundError:
        print(f"Error: Config file not found at {yml_path}")
        exit(1)

    # 将配置字典转换为Namespace对象，方便以.方式访问
    args = Namespace(**config)

    # 运行主函数
    main(args)
