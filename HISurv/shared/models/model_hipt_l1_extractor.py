import torch
import torch.nn as nn
import timm
from pathlib import Path


class HIPT_L1_Extractor(nn.Module):
    """
    HIPT Level 1 Feature Extractor (ViT256-16) - Final Version with pos_embed interpolation.
    """

    def __init__(self, checkpoint_pth: str):
        super().__init__()
        print("--- Initializing HIPT Level 1 Extractor (ViT256-16) ---")

        print("Creating base model architecture: vit_small_patch16_224 with input size 256x256")
        self.model = timm.create_model(
            'vit_small_patch16_224',
            pretrained=False,
            num_classes=0,
            img_size=256
        )

        self._load_checkpoint(checkpoint_pth)

    def _load_checkpoint(self, pth: str):
        pth = Path(pth)
        if not pth.is_file():
            raise FileNotFoundError(f"Checkpoint file not found at: {pth}")

        print(f"Loading checkpoint from: {pth}")
        ckpt = torch.load(pth, map_location="cpu")

        if "teacher" in ckpt:
            print("  > Extracting weights from 'teacher' network.")
            weights = ckpt["teacher"]
        else:
            weights = ckpt.get("state_dict", ckpt)

        remapped_weights = {k[len('backbone.'):]: v for k, v in weights.items() if k.startswith('backbone.')}

        # --- 核心修改：手动处理位置编码插值 ---
        # 1. 从权重字典中单独取出 pos_embed
        pos_embed_ckpt = remapped_weights['pos_embed']

        # 2. 从模型中获取 CLS token 的部分
        pos_embed_model = self.model.pos_embed
        cls_pos_embed = pos_embed_model[:, 0:1, :]  # CLS token's pos_embed

        # 3. 对 patch 的位置编码进行插值
        patch_pos_embed_ckpt = pos_embed_ckpt[:, 1:, :]  # Shape: [1, 196, 384]

        # 将其 reshape 成 2D 网格形状
        num_patches_orig = patch_pos_embed_ckpt.shape[1]
        orig_size = int(num_patches_orig ** 0.5)  # sqrt(196) = 14
        patch_pos_embed_ckpt = patch_pos_embed_ckpt.reshape(1, orig_size, orig_size, -1).permute(0, 3, 1, 2)

        # 目标尺寸 (256x256 输入 -> 16x16 patch grid)
        num_patches_target = self.model.patch_embed.num_patches
        target_size = int(num_patches_target ** 0.5)  # sqrt(256) = 16

        # 进行插值
        print(
            f"  > Interpolating positional embedding from {orig_size}x{orig_size} to {target_size}x{target_size} grid.")
        patch_pos_embed_interpolated = nn.functional.interpolate(
            patch_pos_embed_ckpt,
            size=(target_size, target_size),
            mode='bicubic',
            align_corners=False,
        )

        # Reshape 回序列形状
        patch_pos_embed_interpolated = patch_pos_embed_interpolated.permute(0, 2, 3, 1).flatten(1, 2)

        # 4. 拼接 CLS token 和插值后的 patch 位置编码
        final_pos_embed = torch.cat((cls_pos_embed, patch_pos_embed_interpolated), dim=1)

        # 5. 将处理好的 pos_embed 更新回权重字典
        remapped_weights['pos_embed'] = final_pos_embed
        # ----------------------------------------------

        missing, unexpected = self.model.load_state_dict(remapped_weights, strict=False)

        print(f"Level 1 Model loaded.")
        if missing:
            print(f"  > Missing keys: {missing}")
        if unexpected:
            print(f"  > Unexpected keys (ignored): {unexpected}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回每个 256x256 patch 内部的 16x16 token 序列嵌入（不含 CLS）。
        形状: [B, 256, C]
        """
        # timm 的 ViT 提供 forward_features 返回 [B, N+1, C] 的序列 (含 CLS)
        if not hasattr(self.model, 'forward_features'):
            raise RuntimeError('Underlying ViT model does not expose forward_features')

        feats = self.model.forward_features(x)
        # 某些 timm 版本可能返回字典或元组，做个保守处理
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        if isinstance(feats, dict):
            # 常见键为 "x" 或 "tokens"
            feats = feats.get('x', feats.get('tokens'))

        if feats is None or feats.dim() != 3 or feats.shape[1] < 2:
            raise RuntimeError('forward_features did not return a token sequence as expected')

        # 移除 CLS，保留 16x16=256 个 patch token
        tokens = feats[:, 1:, :]
        return tokens