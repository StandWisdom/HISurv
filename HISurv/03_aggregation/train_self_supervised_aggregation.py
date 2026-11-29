"""
自监督聚合模型训练
输入：2048×2048区域的64个patch特征（64×1024）
输出：1×1024全局特征
训练：对比学习（完整版 vs 随机版）

使用方法：
python train_self_supervised_aggregation.py \
    --feature_dir /path/to/UNI_features \
    --save_dir ./models/aggregator_PAAD \
    --batch_size 32 \
    --epochs 100
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
from tqdm import tqdm
import argparse
import yaml
from pathlib import Path


class RegionAggregationDataset(Dataset):
    """
    从UNI特征文件中构建2048×2048区域样本
    """
    def __init__(self, feature_dir, region_size=2048, patch_size=256, min_patches=16):
        """
        Args:
            feature_dir: UNI特征目录
            region_size: 区域大小（像素，20x下，Level-0坐标系中是4096）
            patch_size: patch大小（像素，20x下，Level-0坐标系中是512）
            min_patches: 区域内最少patch数量
        """
        self.feature_dir = feature_dir
        self.region_size = region_size
        self.patch_size = patch_size
        self.min_patches = min_patches
        
        # Level-0坐标系中的实际区域大小（20x倍率的2倍）
        self.region_size_level0 = region_size * 2  # 2048 * 2 = 4096
        
        self.patches_per_side = region_size // patch_size  # 2048/256 = 8
        self.patches_per_region = self.patches_per_side ** 2  # 64
        
        # 加载所有WSI的特征并构建区域
        self.regions = self._build_regions()
        
        print(f"\n数据集统计:")
        print(f"  总区域数: {len(self.regions)}")
        if len(self.regions) > 0:
            patch_counts = [len(r['features']) for r in self.regions]
            print(f"  平均patch数/区域: {np.mean(patch_counts):.1f}")
            print(f"  patch数范围: [{min(patch_counts)}, {max(patch_counts)}]")
    
    def _build_regions(self):
        """构建所有2048×2048区域"""
        regions = []
        
        feature_dir_path = Path(self.feature_dir)
        slide_dirs = [d for d in feature_dir_path.iterdir() if d.is_dir()]
        
        print(f"\n正在从 {len(slide_dirs)} 个WSI构建区域...")
        
        for slide_dir in tqdm(slide_dirs, desc="Building regions"):
            feat_file = slide_dir / '20x.pkl'
            if not feat_file.exists():
                continue
            
            try:
                with open(feat_file, 'rb') as f:
                    data = pickle.load(f)
                
                features = data['features']  # [N, 1024]
                coords = data['coords']      # [N, 2] Level-0坐标
                
                # 转换为numpy并确保float32
                if isinstance(features, torch.Tensor):
                    features = features.float().numpy()  # ✅ FIX: 确保float32
                else:
                    features = np.array(features, dtype=np.float32)
                
                if isinstance(coords, torch.Tensor):
                    coords = coords.numpy()
                else:
                    coords = np.array(coords)
                
                # ✅ 验证数据格式
                if len(features.shape) != 2 or features.shape[1] != 1024:
                    print(f"  Warning: Unexpected feature shape {features.shape} for {slide_dir.name}, expected [N, 1024], skipping")
                    continue
                if len(coords.shape) != 2 or coords.shape[1] != 2:
                    print(f"  Warning: Unexpected coords shape {coords.shape} for {slide_dir.name}, expected [N, 2], skipping")
                    continue
                
                # 将坐标划分到region_size_level0×region_size_level0网格
                grid_coords = coords // self.region_size_level0  # [N, 2]
                unique_grids = np.unique(grid_coords, axis=0)
                
                for grid in unique_grids:
                    # 获取该grid内的所有patch
                    mask = (grid_coords == grid).all(axis=1)
                    region_feats = features[mask]  # [M, 1024]
                    region_coords = coords[mask]   # [M, 2]
                    
                    # 至少需要一定数量的patch
                    if len(region_feats) < self.min_patches:
                        continue
                    
                    regions.append({
                        'features': region_feats.astype(np.float32),
                        'coords': region_coords,
                        'slide_id': slide_dir.name,
                        'grid': grid
                    })
                    
            except Exception as e:
                print(f"  Warning: Failed to load {slide_dir.name}: {e}")
                continue
        
        return regions
    
    def __len__(self):
        return len(self.regions)
    
    def __getitem__(self, idx):
        """
        返回一个区域的完整版和随机版
        """
        region = self.regions[idx]
        feats = region['features']  # [M, 1024]
        
        M = len(feats)
        
        # 如果patch数量不足64，用padding补齐
        if M < self.patches_per_region:
            # Padding
            pad_feats = np.zeros((self.patches_per_region - M, 1024), dtype=np.float32)
            feats_padded = np.vstack([feats, pad_feats])
            mask = np.concatenate([np.ones(M), np.zeros(self.patches_per_region - M)])
        else:
            # 如果超过64，随机采样64个
            indices = np.random.choice(M, self.patches_per_region, replace=False)
            feats_padded = feats[indices]
            mask = np.ones(self.patches_per_region)
        
        # 完整版：原始特征
        feat_complete = torch.from_numpy(feats_padded).float()  # [64, 1024]
        
        # 随机版：打乱 + 部分遮挡 + 噪声
        feat_random = feat_complete.clone()
        
        # 策略1: 随机打乱（30%概率）
        if np.random.rand() < 0.3:
            perm = torch.randperm(self.patches_per_region)
            feat_random = feat_random[perm]
        
        # 策略2: 随机遮挡（mask掉20-40%的patch）
        mask_ratio = np.random.uniform(0.2, 0.4)
        num_mask = int(self.patches_per_region * mask_ratio)
        mask_indices = np.random.choice(self.patches_per_region, num_mask, replace=False)
        feat_random[mask_indices] = 0
        
        # 策略3: 添加噪声（10%概率）
        if np.random.rand() < 0.1:
            noise = torch.randn_like(feat_random) * 0.1
            feat_random = feat_random + noise
        
        return feat_complete, feat_random, torch.from_numpy(mask).float()


class TransformerAggregator(nn.Module):
    """
    Transformer编码器：64×1024 → 1×1024
    """
    def __init__(self, input_dim=1024, hidden_dim=512, num_heads=8, 
                 num_layers=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 位置编码（学习的）
        self.pos_embed = nn.Parameter(torch.randn(1, 64, hidden_dim) * 0.02)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
        # LayerNorm
        self.norm = nn.LayerNorm(input_dim)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: [B, 64, 1024]
            mask: [B, 64] - 1表示有效patch，0表示padding
        Returns:
            global_feat: [B, 1024]
        """
        B, N, C = x.shape
        
        # 投影到hidden_dim
        x = self.input_proj(x)  # [B, 64, hidden_dim]
        
        # 添加位置编码
        x = x + self.pos_embed
        
        # Transformer编码
        # mask格式：True表示要mask掉的位置
        if mask is not None:
            attn_mask = (mask == 0)  # [B, 64]
        else:
            attn_mask = None
        
        x = self.transformer(x, src_key_padding_mask=attn_mask)  # [B, 64, hidden_dim]
        
        # 全局池化（平均池化，只对有效patch）
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)  # [B, 64, 1]
            x_masked = x * mask_expanded
            global_feat = x_masked.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            global_feat = x.mean(dim=1)  # [B, hidden_dim]
        
        # 投影回原始维度
        global_feat = self.output_proj(global_feat)  # [B, 1024]
        global_feat = self.norm(global_feat)
        
        return global_feat


def contrastive_loss(feat1, feat2, temperature=0.07):
    """
    对比损失：完整版 vs 随机版
    使用InfoNCE loss
    """
    B = feat1.shape[0]
    
    # L2归一化
    feat1 = F.normalize(feat1, dim=1)
    feat2 = F.normalize(feat2, dim=1)
    
    # 计算相似度矩阵
    logits = torch.mm(feat1, feat2.t()) / temperature  # [B, B]
    
    # 对角线是正样本，其他是负样本
    labels = torch.arange(B, device=feat1.device)
    
    # 双向对比损失
    loss_12 = F.cross_entropy(logits, labels)
    loss_21 = F.cross_entropy(logits.t(), labels)
    
    loss = (loss_12 + loss_21) / 2
    
    return loss


def train_aggregator(args):
    """训练自监督聚合模型（带验证集）"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 数据集
    print("\n" + "="*70)
    print("加载数据集")
    print("="*70)
    dataset = RegionAggregationDataset(
        feature_dir=args.feature_dir,
        region_size=args.region_size,
        patch_size=args.patch_size
    )
    
    if len(dataset) == 0:
        raise ValueError("数据集为空！请检查feature_dir路径")
    
    # ✅ 划分训练集和验证集（80%训练，20%验证）
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定随机种子
    )
    
    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_dataset)} 个区域")
    print(f"  验证集: {len(val_dataset)} 个区域")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 模型
    print("\n" + "="*70)
    print("初始化模型")
    print("="*70)
    model = TransformerAggregator(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    print(f"模型参数: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 创建训练日志文件
    log_file = os.path.join(args.save_dir, 'training_log.txt')
    with open(log_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("训练配置\n")
        f.write("="*70 + "\n")
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")
        f.write("\n" + "="*70 + "\n")
        f.write("训练日志\n")
        f.write("="*70 + "\n")
    
    # 训练循环
    print("\n" + "="*70)
    print("开始训练")
    print("="*70)
    
    best_loss = float('inf')
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10  # 早停耐心值
    
    for epoch in range(args.epochs):
        # ========== 训练阶段 ==========
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        
        for feat_complete, feat_random, mask in pbar:
            feat_complete = feat_complete.to(device)
            feat_random = feat_random.to(device)
            mask = mask.to(device)
            
            # 前向传播
            global_complete = model(feat_complete, mask)
            global_random = model(feat_random, mask)
            
            # 对比损失
            loss = contrastive_loss(global_complete, global_random, args.temperature)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = total_loss / len(train_loader)
        
        # ========== 验证阶段 ==========
        model.eval()
        val_loss = 0
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]")
            for feat_complete, feat_random, mask in pbar_val:
                feat_complete = feat_complete.to(device)
                feat_random = feat_random.to(device)
                mask = mask.to(device)
                
                global_complete = model(feat_complete, mask)
                global_random = model(feat_random, mask)
                
                loss = contrastive_loss(global_complete, global_random, args.temperature)
                val_loss += loss.item()
                pbar_val.set_postfix({'val_loss': f'{loss.item():.4f}'})
        
        avg_val_loss = val_loss / len(val_loader)
        current_lr = scheduler.get_last_lr()[0]
        
        # 打印训练和验证损失
        log_msg = f"Epoch {epoch+1}/{args.epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {current_lr:.6f}"
        print(log_msg)
        
        # 写入日志文件
        with open(log_file, 'a') as f:
            f.write(log_msg + "\n")
        
        scheduler.step()
        
        # 保存最佳模型（基于验证损失）
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_path = os.path.join(args.save_dir, 'aggregator_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }, best_model_path)
            print(f"✓ Saved best model (val_loss: {avg_val_loss:.4f}): {best_model_path}")
        else:
            patience_counter += 1
            print(f"  EarlyStopping counter: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"\n⚠️  Early stopping triggered after {epoch+1} epochs")
                break
        
        # 保存定期checkpoint
        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(args.save_dir, f'aggregator_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }, checkpoint_path)
            print(f"✓ Saved checkpoint: {checkpoint_path}")
    
    # 保存最终模型
    final_path = os.path.join(args.save_dir, 'aggregator_final.pth')
    torch.save(model.state_dict(), final_path)
    
    # 训练总结
    print(f"\n✅ 训练完成！模型已保存到: {args.save_dir}")
    print(f"   - 最佳模型: aggregator_best.pth (Best Val Loss: {best_val_loss:.4f})")
    print(f"   - 最终模型: aggregator_final.pth")
    print(f"   - Checkpoints: aggregator_epoch*.pth")
    print(f"   - 训练日志: training_log.txt")
    
    # 写入训练总结到日志
    with open(log_file, 'a') as f:
        f.write("\n" + "="*70 + "\n")
        f.write("训练总结\n")
        f.write("="*70 + "\n")
        f.write(f"最佳验证Loss: {best_val_loss:.4f}\n")
        f.write(f"总训练轮数: {epoch + 1}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练自监督聚合模型')
    
    # ✅ 添加yaml配置文件支持
    parser.add_argument('--yml_opt_path', type=str, default=None,
                       help='YAML配置文件路径（相对于configs/train_aggregator/）')
    
    # 数据参数
    parser.add_argument('--feature_dir', type=str, default=None,
                       help='UNI特征目录')
    parser.add_argument('--save_dir', type=str, default='./models/aggregator',
                       help='模型保存目录')
    parser.add_argument('--region_size', type=int, default=2048,
                       help='区域大小（像素，20x下）')
    parser.add_argument('--patch_size', type=int, default=256,
                       help='Patch大小（像素）')
    
    # 模型参数
    parser.add_argument('--input_dim', type=int, default=1024,
                       help='UNI特征维度')
    parser.add_argument('--hidden_dim', type=int, default=512,
                       help='Transformer隐藏层维度')
    parser.add_argument('--num_heads', type=int, default=8,
                       help='注意力头数')
    parser.add_argument('--num_layers', type=int, default=4,
                       help='Transformer层数')
    parser.add_argument('--dropout', type=float, default=0.1)
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--temperature', type=float, default=0.07,
                       help='对比学习温度参数')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_interval', type=int, default=10,
                       help='每N个epoch保存一次checkpoint')
    
    args = parser.parse_args()
    
    # ✅ 如果提供了yaml配置文件，加载它
    if args.yml_opt_path is not None:
        import yaml
        
        # 构建配置文件路径
        if not args.yml_opt_path.endswith('.yml'):
            yml_path = f'./configs/train_aggregator/{args.yml_opt_path}.yml'
        else:
            yml_path = args.yml_opt_path
        
        print(f"Loaded configs from {yml_path}")
        
        with open(yml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # 用yaml中的值覆盖命令行参数的默认值
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    
    # ✅ 验证必需参数
    if args.feature_dir is None:
        raise ValueError("必须提供 --feature_dir 或在yaml配置文件中指定 feature_dir")
    
    print("="*70)
    print("自监督聚合模型训练")
    print("="*70)
    print(f"\n配置:")
    for arg, value in vars(args).items():
        if arg != 'yml_opt_path':  # 不显示yml_opt_path
            print(f"  {arg}: {value}")
    
    train_aggregator(args)

