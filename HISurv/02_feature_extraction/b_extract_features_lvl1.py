import torch
import torch.nn as nn
import numpy as np
import os
import glob
import pickle
import time
import argparse
from argparse import Namespace
import yaml

# 设置环境变量禁用NVML监控，解决驱动版本不匹配问题
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
# 禁用GPU监控相关功能，避免NVML错误
import warnings
warnings.filterwarnings("ignore", message="Can't initialize NVML")

from torchvision import transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
import openslide
from openslide.deepzoom import DeepZoomGenerator
from tqdm import tqdm
from torch.cuda.amp import autocast
from sklearn.cluster import KMeans
import numpy as np


def torch_kmeans(x: torch.Tensor, k: int, n_init: int = 1, max_iter: int = 15) -> torch.Tensor:
    """
    轻量GPU版K-means，适用于小样本(这里固定N=256)。
    Args:
        x: [N, C] float32/float16 on CUDA
        k: clusters
        n_init: 重复次数，取loss最小的结果
        max_iter: 迭代次数
    Returns:
        labels: [N] long (CPU)
    """
    device = x.device
    x = x.float()
    best_labels = None
    best_inertia = None
    N = x.shape[0]
    for _ in range(max(1, n_init)):
        # k-means++ 简化初始化：从随机样本开始+基于距离的概率选择
        centroids = x[torch.randint(0, N, (1,), device=device)]
        for _sel in range(1, k):
            d2 = torch.cdist(x, centroids, p=2).pow(2).min(dim=1).values + 1e-8
            probs = d2 / d2.sum()
            next_idx = torch.multinomial(probs, 1)
            centroids = torch.cat([centroids, x[next_idx]], dim=0)
        # 迭代
        for _it in range(max_iter):
            d2 = torch.cdist(x, centroids, p=2)
            labels = d2.argmin(dim=1)
            new_centroids = []
            for ci in range(k):
                m = labels == ci
                if m.any():
                    new_centroids.append(x[m].mean(dim=0))
                else:
                    # 空簇回填随机点
                    new_centroids.append(x[torch.randint(0, N, (1,), device=device)].squeeze(0))
            new_centroids = torch.stack(new_centroids, dim=0)
            if torch.allclose(new_centroids, centroids, rtol=0., atol=1e-4):
                centroids = new_centroids
                break
            centroids = new_centroids
        inertia = torch.cdist(x, centroids, p=2).min(dim=1).values.pow(2).sum()
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.detach().cpu()
    return best_labels


def batched_kmeans(x_bnc: torch.Tensor, k: int, n_init: int = 1, max_iter: int = 10) -> torch.Tensor:
    """
    Batched K-means on GPU.
    Args:
        x_bnc: [B, N, C] float tensor on CUDA
        k: number of clusters
        n_init: repetitions, keep best inertia
        max_iter: iterations per init
    Returns:
        labels: [B, N] long (CPU)
    """
    device = x_bnc.device
    B, N, C = x_bnc.shape
    x_bnc = x_bnc.float()
    best_labels = None
    best_inertia = None
    for _ in range(max(1, n_init)):
        # random init per batch
        init_idx = torch.randint(0, N, (B, k), device=device)
        # gather centroids: [B, k, C]
        batch_ids = torch.arange(B, device=device)[:, None].expand(B, k)
        centroids = x_bnc[batch_ids, init_idx]  # [B,k,C]
        for _it in range(max_iter):
            # distances: [B, N, k]
            d2 = torch.cdist(x_bnc, centroids, p=2)
            labels = d2.argmin(dim=2)  # [B,N]
            # one-hot assign
            assign = F.one_hot(labels, num_classes=k).float()  # [B,N,k]
            # numerator: [B,k,C]
            num = torch.einsum('bnk,bnc->bkc', assign, x_bnc)
            den = assign.sum(dim=1).clamp_min(1.0)  # [B,k]
            new_centroids = num / den.unsqueeze(-1)
            if torch.allclose(new_centroids, centroids, rtol=0., atol=1e-4):
                centroids = new_centroids
                break
            centroids = new_centroids
        # inertia
        d2 = torch.cdist(x_bnc, centroids, p=2).min(dim=2).values.pow(2).sum(dim=1)  # [B]
        inertia = d2.sum()  # scalar
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.detach().cpu()
    return best_labels

from datasets.dataset_h5 import Whole_Slide_Bag_FP  # 确保这个文件中的 Whole_Slide_Bag_FP 是我们修改过的新版本
from patch_runtime import get_model, ordered_yaml

# 全局设备变量
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def compute_features_L1(slide, address_pth, output_path, model, batch_size=256, num_workers=4, target_patch_size=256):
    """
    为单个 WSI 的所有 256x256 patch 计算第一层级特征。
    """
    with open(address_pth, 'rb') as f:
        address_dict = pickle.load(f)

    # --- 增加对空 patch 列表的检查 ---
    if len(address_dict['address']) == 0:
        print("  [Warning] No patches found for this WSI. Skipping feature extraction.")

        # 动态获取模型特征维度
        if isinstance(model, nn.DataParallel):
            feature_dim = model.module.model.embed_dim
        else:
            feature_dim = model.model.embed_dim

        asset_dict = {'features': torch.empty(0, feature_dim), 'coords': np.empty((0, 2))}
        with open(output_path, 'wb') as f:
            pickle.dump(asset_dict, f)
        print(f"  [Success] Empty feature file saved to {output_path}")
        return

    # 从地址文件中获取WSI的切片参数
    wsi_patch_size = address_dict.get("information", {}).get("patch_size", 256)
    dz_level_idx = address_dict.get("information", {}).get("DeepZoomGenerator_idx", 16)

    dz = DeepZoomGenerator(slide, tile_size=wsi_patch_size, overlap=0, limit_bounds=False)

    # --- 改进：支持病理图像专用归一化 + 适度颜色增强 ---
    # 优先使用配置中的病理图像归一化参数，否则使用ImageNet默认值
    mean = tuple(getattr(args, 'normalize_mean', (0.485, 0.456, 0.406)))
    std = tuple(getattr(args, 'normalize_std', (0.229, 0.224, 0.225)))
    
    transform_list = []
    # 颜色增强：仅用于提取时，参数应保守以保持病理特征
    if getattr(args, 'use_color_jitter', False):
        jitter_params = getattr(args, 'jitter_params', [0.1, 0.1, 0.1, 0.02])  # 降低强度
        transform_list.append(transforms.ColorJitter(*jitter_params))
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    transform = transforms.Compose(transform_list)
    
    # 打印归一化参数用于验证
    print(f"  Using normalization: mean={mean}, std={std}")
    # --------------------------------------------------

    dataset = Whole_Slide_Bag_FP(
        slide=slide,
        dz=dz,
        address_array=address_dict["address"],
        dz_idx=dz_level_idx,
        custom_transforms=transform,
        target_patch_size=target_patch_size
    )

    pin = device.type == 'cuda'
    # 只有多进程时才使用persistent_workers
    persistent = num_workers > 0
    loader = DataLoader(dataset=dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, pin_memory=pin, persistent_workers=persistent)

    all_features = []  # CLS 特征 [num_patches, C]
    all_coords = []    # tile 顶点 Level-0 坐标 [num_patches, 2]
    all_token_features = []   # 若仍保存 token 时使用
    all_token_coords = []
    # 流式微环境聚合（不保存原始token）- 改进默认参数
    stream_microenv = bool(getattr(args, 'stream_microenv', False))  # 修复：默认关闭，避免节点爆炸
    microenv_clusters = int(getattr(args, 'microenv_clusters', 1))   # 修复：默认为1（不聚类）
    use_cc = bool(getattr(args, 'microenv_use_connected_components', True))
    spatial_weight = float(getattr(args, 'spatial_weight', 0.05))    # 修复：降低默认值
    me_feats_list = []   # 聚合后的微环境超补丁特征
    me_cent_list = []    # 聚合后的微环境超补丁质心
    
    # ⚠️ 安全检查：警告用户可能的节点爆炸问题
    if stream_microenv and microenv_clusters > 1:
        print(f"\n⚠️  警告：stream_microenv=True 且 microenv_clusters={microenv_clusters}")
        print(f"    这会在每个256×256 patch内部聚类token，导致节点数增加{microenv_clusters}倍！")
        print(f"    预期：{len(dataset)}个patch → 约{len(dataset) * microenv_clusters}个微环境超补丁")
        print(f"    建议：如果不确定，请设置 stream_microenv: false 或 microenv_clusters: 1\n")

    print(f"  Processing {len(dataset)} patches in {len(loader)} batches...")

    for batch, coords in tqdm(loader, desc="  Extracting L1 Features"):
        with torch.no_grad(), autocast(enabled=getattr(args, 'use_fp16', False)):
            try:
                # 添加GPU内存检查和错误恢复
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                
                batch = batch.to(device, non_blocking=True)
                features = model(batch)
            except RuntimeError as e:
                if "CUDA" in str(e) or "memory" in str(e).lower():
                    print(f"\n[Error] CUDA error detected: {e}")
                    print("Attempting recovery...")
                    
                    # 清理GPU内存
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    
                    # 降级到CPU处理：将模型完全移到CPU
                    print("Switching to CPU for this batch...")
                    batch = batch.cpu()
                    
                    # 保存原始模型状态并移到CPU
                    original_device = device
                    model_cpu = model.cpu()
                    
                    # 在CPU上进行推理
                    features = model_cpu(batch)
                    
                    # 检查是否需要token提取
                    tokens_cpu = None
                    if getattr(args, 'save_patch_tokens', False) or getattr(args, 'stream_microenv', True):
                        try:
                            tokens_cpu = model_cpu.forward_tokens(batch)
                        except Exception as token_e:
                            print(f"Token extraction also failed on CPU: {token_e}")
                            tokens_cpu = None
                    
                    # 将模型移回GPU（如果原本在GPU上）
                    if original_device.type == 'cuda':
                        model.to(original_device)
                        features = features.to(original_device)
                        if tokens_cpu is not None:
                            tokens_cpu = tokens_cpu  # 保持在CPU用于后续处理
                else:
                    raise e
            if getattr(args, 'use_fp16', False):
                features = features.half()
            all_features.append(features.cpu())
            # --- 核心修改：coords 现在是 (B, 2) 的张量，直接转为 numpy 即可 ---
            all_coords.append(coords.numpy())

            # 可选：保存 token 或流式生成微环境超补丁（默认流式）
            if getattr(args, 'save_patch_tokens', False) or stream_microenv:
                # 检查是否是CPU降级情况
                if 'tokens_cpu' in locals() and tokens_cpu is not None:
                    # 使用CPU降级时提取的tokens
                    tokens = tokens_cpu.to(device) if device.type == 'cuda' else tokens_cpu
                else:
                    # 正常GPU模式，提取 token 序列 [B, 256, C]
                    try:
                        tokens = model.forward_tokens(batch)
                    except Exception as e:
                        raise RuntimeError(f"forward_tokens() failed: {e}")
                
                # 保存 token 时压半精度
                if getattr(args, 'save_patch_tokens', False):
                    tokens = tokens.half()
                # GPU上继续处理（用于流式KMeans），仅在需要保存token时拷到CPU
                tokens_cpu_save = None
                if getattr(args, 'save_patch_tokens', False):
                    tokens_cpu_save = tokens.detach().cpu()

                # 计算 token 的绝对坐标（以 16x16 步长，中心点）
                # coords: [B, 2] 为每个 256x256 tile 的左上角 Level-0 坐标
                coords_np = coords.numpy()  # [B, 2]
                B = coords_np.shape[0]
                token_grid = 16
                stride = target_patch_size // token_grid  # 256//16=16
                # 构造每个 token 在 tile 内的相对偏移（中心）
                grid_y, grid_x = np.meshgrid(np.arange(token_grid), np.arange(token_grid), indexing='ij')
                rel_x = grid_x.reshape(-1) * stride + stride // 2  # [256]
                rel_y = grid_y.reshape(-1) * stride + stride // 2  # [256]
                rel_xy = np.stack([rel_x, rel_y], axis=1).astype(np.int64)  # [256, 2]

                # 广播加到每个 tile 的左上角坐标上，得到 token 中心的绝对坐标
                base = coords_np[:, None, :]  # [B,1,2]
                tok_xy = base + rel_xy[None, :, :]  # [B,256,2]

                if getattr(args, 'save_patch_tokens', False):
                    all_token_features.append(tokens_cpu_save)
                    all_token_coords.append(tok_xy.astype(np.int64))

                # 流式微环境聚合：GPU加速版本
                if stream_microenv:
                    
                    # 保持tokens在GPU上进行批量处理
                    tokens_gpu = tokens.float()  # [B, 256, C] 保持在GPU
                    B = tokens_gpu.shape[0]
                    
                    # 预计算空间坐标（批量化）
                    rel_ij = torch.stack([
                        torch.arange(16).repeat(16),  # x坐标
                        torch.arange(16).repeat_interleave(16)  # y坐标
                    ], dim=1).float().to(device)  # [256, 2]
                    rel_ij = (rel_ij - 7.5) / 8.0  # 归一化到[-1, 1]
                    
                    # 批量计算空间权重
                    center_distances = torch.norm(rel_ij, dim=1)  # [256]
                    center_weights = torch.exp(-center_distances * 0.5)  # [256]
                    
                    # 批量特征方差计算
                    feat_vars = tokens_gpu.var(dim=2).mean(dim=1)  # [B]
                    adaptive_weights = spatial_weight * (1.0 + 2.0 * feat_vars)  # [B]
                    adaptive_weights = torch.clamp(adaptive_weights, 0.05, 0.3)
                    
                    # 广播空间特征到每个batch
                    spatial_features = rel_ij.unsqueeze(0) * center_weights.unsqueeze(0).unsqueeze(2)  # [1, 256, 2]
                    spatial_features = spatial_features * adaptive_weights.view(B, 1, 1)  # [B, 256, 2]
                    
                    # 拼接特征（在GPU上）
                    feat_cat_gpu = torch.cat([tokens_gpu, spatial_features], dim=2)  # [B, 256, C+2]
                    
                    # GPU批量K-means
                    complexity_factors = torch.clamp(feat_vars * 2, 0, 1)
                    adaptive_ks = (microenv_clusters * (0.8 + 0.4 * complexity_factors)).int()
                    adaptive_ks = torch.clamp(adaptive_ks, 2, 6)
                    
                    # 为了简化，使用固定k值（最常见的）
                    k = int(adaptive_ks.mode().values.item())
                    k = min(max(2, k), 6)
                    
                    # 使用GPU批量K-means
                    labels_batch = batched_kmeans(feat_cat_gpu, k, n_init=3, max_iter=10)  # [B, 256]
                    
                    # 批量特征聚合（在GPU上进行，然后转到CPU）
                    labels_np = labels_batch.cpu().numpy()  # [B, 256]
                    tokens_np = tokens_gpu.cpu().numpy()   # [B, 256, C]
                    
                    # 批量处理每个patch
                    for bi in range(min(B, tok_xy.shape[0])):  # 防止索引越界
                        labels_i = labels_np[bi]  # [256]
                        feat_256 = tokens_np[bi]  # [256, C]
                        xy_256 = tok_xy[bi]       # [256, 2]
                        
                        # 简化的聚类后处理（移除复杂的连通域分析以提升速度）
                        for lab in np.unique(labels_i):
                            mask = labels_i == lab
                            if mask.sum() == 0:
                                continue
                                
                            lab_feats = feat_256[mask]  # [N_lab, C]
                            lab_coords = xy_256[mask]   # [N_lab, 2]
                            
                            if len(lab_feats) > 1:
                                # 简化的加权聚合：仅基于特征相似性
                                lab_center = lab_feats.mean(axis=0, keepdims=True)
                                similarities = np.dot(lab_feats, lab_center.T).flatten()
                                sim_weights = np.exp(similarities - similarities.max())
                                sim_weights = sim_weights / sim_weights.sum()
                                weighted_feat = (lab_feats * sim_weights[:, np.newaxis]).sum(axis=0)
                            else:
                                weighted_feat = lab_feats[0]
                            
                            me_feats_list.append(weighted_feat.astype(np.float16))
                            me_cent_list.append(lab_coords.mean(axis=0).astype(np.float32))
                    
            # GPU内存清理
            del batch, features
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    all_features = torch.cat(all_features, dim=0)
    all_coords = np.concatenate(all_coords, axis=0)

    print(f"\n  CLS (patch) features shape: {all_features.shape}")
    print(f"  Patch coords shape: {all_coords.shape}")

    # 仅保存聚合后的微环境超补丁
    asset_dict = {
        'patch_cls': all_features.half() if getattr(args, 'save_cls_fp16', True) else all_features.float(),
        'patch_coords': all_coords,
    }

    if stream_microenv and len(me_feats_list) > 0:
        me_feats = torch.from_numpy(np.stack(me_feats_list))  # float16
        me_cents = np.stack(me_cent_list)                     # float32
        asset_dict['microenv_features'] = me_feats
        asset_dict['microenv_centroids'] = me_cents
        print(f"  Microenv superpatches saved: {me_feats.shape}, {me_cents.shape}")
        
        # ⚠️ 节点爆炸检测
        patch_count = all_features.shape[0]
        microenv_count = me_feats.shape[0]
        ratio = microenv_count / max(patch_count, 1)
        if ratio > 2.0:
            print(f"\n⚠️⚠️⚠️  警告：检测到节点爆炸！")
            print(f"    原始patch数: {patch_count}")
            print(f"    微环境超补丁数: {microenv_count}")
            print(f"    膨胀比例: {ratio:.1f}x")
            print(f"    这可能导致后续图构建失败或内存溢出！")
            print(f"    建议：重新提取特征，设置 stream_microenv: false 或 microenv_clusters: 1\n")

    # 若仍需保存 token（可选，默认False）
    if getattr(args, 'save_patch_tokens', False) and len(all_token_features) > 0:
        token_feats = torch.cat(all_token_features, dim=0)
        token_xy = np.concatenate(all_token_coords, axis=0)
        N, K, Cdim = token_feats.shape
        asset_dict['token_features'] = token_feats.reshape(N * K, Cdim)
        asset_dict['token_coords'] = token_xy.reshape(N * K, 2)
        print(f"  Token features saved (fp16): {asset_dict['token_features'].shape}, token coords: {asset_dict['token_coords'].shape}")
    with open(output_path, 'wb') as f:
        pickle.dump(asset_dict, f)
    print(f"  [Success] L1 features saved to {output_path}")


def main(args):
    os.makedirs(args.out_feat_dir, exist_ok=True)
    # --- 设备选择：自动回退 CPU ---
    global device
    gpu_ids = getattr(args, 'gpu_ids', [])
    if torch.cuda.is_available() and gpu_ids:
        torch.cuda.set_device(gpu_ids[0])
        device = torch.device(f'cuda:{gpu_ids[0]}')
        # 清理GPU缓存
        torch.cuda.empty_cache()
        # 显示GPU内存信息
        gpu_memory = torch.cuda.get_device_properties(gpu_ids[0]).total_memory / (1024**3)
        print(f"[Info] Using GPU {gpu_ids[0]} - Total Memory: {gpu_memory:.1f}GB")
        print(f"[Info] Batch size: {args.batch_size}")
    else:
        device = torch.device('cpu')
        print("[Warn] No CUDA GPU available, fallback to CPU. This will be much slower.")

    print('Loading HIPT Level 1 Extractor Model...')
    model = get_model(args)
    
    # 添加CUDA错误处理和内存清理
    if device.type == 'cuda':
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print(f"GPU memory before loading model: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
        except Exception as e:
            print(f"CUDA warning: {e}")
            
    model.to(device)
    if len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)
    model.eval()
    
    if device.type == 'cuda':
        print(f"GPU memory after loading model: {torch.cuda.memory_allocated()/1024**3:.2f}GB")

    address_folders = sorted(os.listdir(args.address_dir))

    for i, slide_folder_name in enumerate(address_folders):
        start_time_wsi = time.time()
        print(f"\n--- Processing WSI {i + 1}/{len(address_folders)}: {slide_folder_name} ---")

        output_dir = os.path.join(args.out_feat_dir, slide_folder_name)
        os.makedirs(output_dir, exist_ok=True)

        slide_file_paths = glob.glob(os.path.join(args.wsi_dir, f"{slide_folder_name}.*"))
        if not slide_file_paths:
            print(f"  [Warning] WSI file not found for '{slide_folder_name}'. Skipping.")
            continue

        try:
            wsi = openslide.open_slide(slide_file_paths[0])
        except Exception as e:
            print(f"  [Error] Could not open WSI file: {e}")
            continue

        for rate in args.pyramid_rates:
            address_path = os.path.join(args.address_dir, slide_folder_name, f"{rate}x.pkl")
            output_path = os.path.join(output_dir, f"{rate}x.pkl")

            if not getattr(args, 'no_auto_skip', False) and os.path.exists(output_path):
                print(f"  Output file already exists, skipping: {output_path}")
                continue

            if not os.path.exists(address_path):
                print(f"  [Warning] Address file not found, skipping: {address_path}")
                continue

            # 补丁过滤已在提取阶段完成，这里直接使用

            compute_features_L1(wsi, address_path, output_path, model,
                                batch_size=args.batch_size, num_workers=args.num_workers_num,
                                target_patch_size=256)

        wsi.close()
        print(f"Finished in {time.time() - start_time_wsi:.2f}s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HIPT Level 1 Feature Extraction')
    parser.add_argument('--yml_opt_path', type=str, required=True,
                        help='Name of the YAML config file in configs/b_feature_configs_lvl1/')
    cli_args = parser.parse_args()

    script_dir = os.path.dirname(os.path.realpath(__file__))
    config_dir = os.path.join(script_dir, "configs", "b_feature_configs")
    supplied_config = cli_args.yml_opt_path
    yml_path = supplied_config if os.path.isfile(supplied_config) else os.path.join(
        config_dir, f"{supplied_config}.yml"
    )

    print(f"Attempting to load config from: {yml_path}")

    try:
        with open(yml_path, 'r') as f:
            loader, _ = ordered_yaml()
            config = yaml.load(f, loader)
            print(f"Loaded configs from {yml_path}")
    except FileNotFoundError:
        print(
            f"Error: Config file not found at {yml_path}. Make sure the directory 'configs/b_feature_configs' exists and contains your YAML file.")
        exit(1)

    args = Namespace(**config)
    main(args)