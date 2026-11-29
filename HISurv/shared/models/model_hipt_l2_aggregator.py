import torch
import torch.nn as nn
from pathlib import Path
import timm
import math


class HIPT_L2_Aggregator(nn.Module):
    """
    HIPT Level 2 Feature Aggregator (ViT4096-256) - Final Version.
    This model's structure and weight loading are precisely tailored to the provided checkpoint.
    """

    def __init__(self, checkpoint_pth: str, l1_dim: int = 384, l2_dim: int = 192):
        super().__init__()

        print("--- Initializing Final HIPT Level 2 Aggregator (ViT4096-256) ---")

        # --- 1. 定义与权重文件精确匹配的模型结构 ---

        # L1到L2的线性投影层，权重文件中的键名是 'phi'
        self.phi = nn.Sequential(nn.Linear(l1_dim, l2_dim), nn.GELU())

        # 使用 timm 来创建 Transformer 主体，以匹配权重文件中的 'blocks' 命名
        # 我们创建一个虚拟的 ViT，然后只取它的 Transformer blocks 部分
        # 注意：这里的参数 (depth=6, n_heads=3) 需要与您的模型匹配
        # 从 Unexpected Keys 的数量 'blocks.5...' 来看，您的模型有 6 层
        # 从 qkv_weight (576) / l2_dim (192) = 3 来看，有 3 个头
        temp_vit = timm.create_model(
            'vit_tiny_patch16_224',  # 使用一个类似结构的模板
            num_classes=0,
            embed_dim=l2_dim,
            depth=6,
            num_heads=3
        )
        self.blocks = temp_vit.blocks
        self.norm = temp_vit.norm  # 权重文件里有 'norm.weight', 'norm.bias'

        # CLS token 和 位置编码，维度为 L2 的维度
        self.cls_token = nn.Parameter(torch.zeros(1, 1, l2_dim))
        # 我们创建与权重文件匹配的尺寸，稍后在forward中进行插值
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, l2_dim))

        # --- 2. 加载权重 ---
        self._load_checkpoint(checkpoint_pth)

    def _load_checkpoint(self, pth: str):
        pth = Path(pth)
        if not pth.is_file():
            raise FileNotFoundError(f"Checkpoint file not found at: {pth}")

        print(f"Loading checkpoint from: {pth}")
        ckpt = torch.load(pth, map_location="cpu")

        print("  > Extracting weights from 'teacher' network.")
        weights = ckpt["teacher"]

        # 移除 'backbone.' 前缀
        remapped_weights = {k[len('backbone.'):]: v for k, v in weights.items() if k.startswith('backbone.')}

        # 使用 strict=False，因为我们不加载DINO的投影头 (head)
        missing, unexpected = self.load_state_dict(remapped_weights, strict=False)

        print("Level 2 Model loaded successfully.")
        if missing:
            print(f"  > Missing keys (should be empty or head-related): {missing}")
        if unexpected:
            print(f"  > Unexpected keys (should be DINO head): {unexpected}")

    def _interpolate_pos_embed(self, x):
        """
        为任意长度的序列生成与之匹配的pos_embed：
        - 计算 grid_new = ceil(sqrt(num_patches))，插值到 grid_new×grid_new
        - 再裁剪前 num_patches 个位置，拼接 CLS
        """
        if self.pos_embed.shape[1] == x.shape[1]:
            return self.pos_embed

        num_tokens = x.shape[1] - 1  # 不含CLS
        num_extra_tokens = 1

        # 原始 patch 网格尺寸
        orig_size = int((self.pos_embed.shape[1] - num_extra_tokens) ** 0.5)
        grid_new = int(math.ceil(num_tokens ** 0.5))

        pos_embed_cls = self.pos_embed[:, :num_extra_tokens]
        pos_embed_patches = self.pos_embed[:, num_extra_tokens:]

        # [1, embed, H, W]
        pos_embed_patches = pos_embed_patches.reshape(1, orig_size, orig_size, -1).permute(0, 3, 1, 2)
        pos_embed_patches = nn.functional.interpolate(
            pos_embed_patches, size=(grid_new, grid_new), mode='bicubic', align_corners=False
        )
        # [1, grid_new*grid_new, embed]
        pos_embed_patches = pos_embed_patches.permute(0, 2, 3, 1).flatten(1, 2)
        pos_embed_patches = pos_embed_patches[:, :num_tokens, :]

        return torch.cat((pos_embed_cls, pos_embed_patches), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): A sequence of Level 1 features, shape (B, 256, 384).
        """
        # 1. 投影
        x = self.phi(x)

        # 2. 添加 CLS token
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)

        # 3. 添加插值后的位置编码
        x = x + self._interpolate_pos_embed(x)

        # 4. 通过 Transformer
        x = self.blocks(x)
        x = self.norm(x)

        # 5. 返回 CLS token 的输出
        final_feature = x[:, 0]

        return final_feature

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回经过 L2 上下文增强后的每个 patch 的表示（不含 CLS）。
        输入: x 形状 (B, N, l1_dim)，N 为区域内 patch 数（通常<=256）。
        输出: 形状 (B, N, l2_dim)
        """
        # 1. 投影到 L2 维度
        x = self.phi(x)

        # 2. 添加 CLS token
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)

        # 3. 添加插值后的位置编码
        x = x + self._interpolate_pos_embed(x)

        # 4. 通过 Transformer
        x = self.blocks(x)
        x = self.norm(x)

        # 5. 返回不含 CLS 的序列
        return x[:, 1:, :]