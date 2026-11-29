import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import argparse
from argparse import Namespace
import yaml
from tqdm import tqdm
from patch_runtime import get_model, ordered_yaml
from torch.cuda.amp import autocast

# device 默认值，后续在 main 内根据 args.gpu_ids 重设或回退
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main(args):
    global device
    # --- 设备选择：若 GPU 可用且配置了 gpu_ids，则使用指定 GPU；否则回退 CPU ---
    if torch.cuda.is_available() and getattr(args, 'gpu_ids', []):
        torch.cuda.set_device(args.gpu_ids[0])
        device = torch.device('cuda')
        print(f"[Info] Using GPU {args.gpu_ids[0]}")
    else:
        device = torch.device('cpu')
        print("[Warn] No CUDA GPU available, fallback to CPU. L2 aggregation will be slower.")
    use_fp16 = getattr(args, 'use_fp16', False) and device.type == 'cuda'
    # 加载第二层级模型
    print("Loading HIPT Level 2 Aggregator Model...")
    model = get_model(args)
    model.to(device)
    model.eval()

    # 遍历第一层级的特征文件
    lvl1_feat_dir = args.lvl1_feat_dir
    out_feat_dir = args.out_feat_dir
    os.makedirs(out_feat_dir, exist_ok=True)

    wsi_folders = sorted([d for d in os.listdir(lvl1_feat_dir) if os.path.isdir(os.path.join(lvl1_feat_dir, d))])

    # 动态读取参数（若 YAML 未提供则退回默认）
    WSI_PATCH_SIZE = getattr(args, 'wsi_patch_size', 4096)
    TILE_SIZE = getattr(args, 'tile_size', 256)
    TILES_PER_DIM = WSI_PATCH_SIZE // TILE_SIZE

    # 新增：跳过补丁过少的节点
    density_threshold = getattr(args, 'density_threshold', 0.05)  # 占比低于该阈值则跳过

    for i, slide_folder_name in enumerate(wsi_folders):
        print(f"\n--- Aggregating WSI {i + 1}/{len(wsi_folders)}: {slide_folder_name} ---")

        lvl1_feat_path = os.path.join(lvl1_feat_dir, slide_folder_name, "20x.pkl")
        if not os.path.exists(lvl1_feat_path):
            print(f"  [Warning] Level 1 feature file not found for {slide_folder_name}. Skipping.")
            continue

        with open(lvl1_feat_path, 'rb') as f:
            data = pickle.load(f)
        features_lvl1 = data['features']
        coords_lvl1 = data['coords']

        # --- 核心修正：直接使用 Level 0 像素坐标进行分组 ---
        # coords_lvl1 现在已经是 (x, y) 像素坐标了，我们直接用它来计算所属的大网格ID
        grid_coords = coords_lvl1 // WSI_PATCH_SIZE
        # ----------------------------------------------------

        grouped_patches = {}
        for idx, (gx, gy) in enumerate(grid_coords):
            grid_id = (gx, gy)
            if grid_id not in grouped_patches:
                grouped_patches[grid_id] = []

            # 计算在4096网格内的相对位置索引 (0-255)
            rel_x = (coords_lvl1[idx, 0] % WSI_PATCH_SIZE) // TILE_SIZE
            rel_y = (coords_lvl1[idx, 1] % WSI_PATCH_SIZE) // TILE_SIZE
            pos_idx = rel_y * TILES_PER_DIM + rel_x

            grouped_patches[grid_id].append((pos_idx, features_lvl1[idx]))

        final_features = []
        final_coords = []

        print(f"  Found {len(grouped_patches)} large regions to process.")
        for grid_id, patches in tqdm(grouped_patches.items(), desc="  Aggregating regions"):
            node_density = len(patches) / (TILES_PER_DIM ** 2)
            if node_density < density_threshold:
                # 跳过空洞 / 稀疏区域
                continue

            sequence = torch.zeros(TILES_PER_DIM ** 2, features_lvl1.shape[1],
                                 device=device,
                                 dtype=torch.float16 if use_fp16 else torch.float32)
            for pos_idx, feat in patches:
                sequence[pos_idx] = feat

            with torch.no_grad(), autocast(enabled=use_fp16):
                input_seq = sequence.unsqueeze(0)
                output_feat = model(input_seq).to(torch.float16 if use_fp16 else torch.float32)
            output_feat = output_feat.cpu()

            # ---- 节点密度 scalar ----
            patch_density = torch.tensor([[node_density]], dtype=output_feat.dtype)
            output_feat = torch.cat([output_feat, patch_density], dim=1)  # -> 193-D

            final_features.append(output_feat)
            final_coords.append(np.array(grid_id) * WSI_PATCH_SIZE)

        if not final_features:
            print("  [Warning] No features were aggregated for this WSI.")
            continue

        final_features = torch.cat(final_features, dim=0)
        if use_fp16:
            final_features = final_features.half()
        final_coords = np.array(final_coords)

        output_folder = os.path.join(out_feat_dir, slide_folder_name)
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(output_folder, "20x.pkl")

        asset_dict = {'features': final_features, 'coords': final_coords}
        with open(output_path, 'wb') as f:
            pickle.dump(asset_dict, f)
        print(f"\n  [Success] Final features saved to {output_path}. Shape: {final_features.shape}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HIPT Level 2 Feature Aggregation')
    parser.add_argument('--yml_opt_path', type=str, default='TCGA_PAAD_hipt_lvl2')
    cli_args = parser.parse_args()

    script_dir = os.path.dirname(os.path.realpath(__file__))
    config_dir = os.path.join(script_dir, "configs", "c_aggregate_configs_lvl2")
    supplied_config = cli_args.yml_opt_path
    yml_path = supplied_config if os.path.isfile(supplied_config) else os.path.join(
        config_dir, f"{supplied_config}.yml"
    )

    print(f"Attempting to load config from: {yml_path}")
    with open(yml_path, 'r') as f:
        loader, _ = ordered_yaml()
        config = yaml.load(f, loader)
    args = Namespace(**config)
    main(args)