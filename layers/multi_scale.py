import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.attention import LightweightSparseAttention


class ScaleBlock(nn.Module):
    """单一尺度的Patch提取 + 注意力建模"""

    def __init__(self, d_model, n_heads, patch_size, stride, dropout=0.1, factor=5):
        """
        Args:
            patch_size: patch大小（窗口大小）
            stride: 步长
        """
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride

        # Patch投影
        self.patch_embed = nn.Linear(patch_size * d_model, d_model)

        # 稀疏注意力（在patch序列上）
        self.attention = LightweightSparseAttention(
            d_model, n_heads, factor=factor, dropout=dropout
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, T, d_model)
        Returns: (B, T, d_model) - 插值回原始长度
        """
        B, T, C = x.shape

        # 提取patches：滑动窗口分块
        # 使用unfold将序列切成重叠的patch
        if T < self.patch_size:
            # 序列太短时直接自注意力
            out, _ = self.attention(x, x, x)
            return self.norm(x + out)

        # 将序列padding到可整除patch_size
        pad_len = (self.patch_size - T % self.patch_size) % self.patch_size
        if pad_len > 0:
            x_pad = F.pad(x.permute(0, 2, 1), (0, pad_len)).permute(0, 2, 1)
        else:
            x_pad = x

        T_pad = x_pad.size(1)
        num_patches = (T_pad - self.patch_size) // self.stride + 1

        # 用unfold提取patches: (B, num_patches, patch_size*C)
        x_unfold = x_pad.unfold(1, self.patch_size, self.stride)  # (B, num_patches, C, patch_size)
        x_unfold = x_unfold.contiguous().view(B, num_patches, -1)  # (B, num_patches, patch_size*C)

        # patch嵌入
        patches = self.patch_embed(x_unfold)  # (B, num_patches, d_model)

        # 稀疏注意力
        attn_out, _ = self.attention(patches, patches, patches)
        patches = self.norm(patches + attn_out)
        patches = self.norm2(patches + self.ffn(patches))

        # 插值回原始长度
        out = F.interpolate(
            patches.permute(0, 2, 1),
            size=T,
            mode='linear',
            align_corners=False
        ).permute(0, 2, 1)  # (B, T, d_model)

        return out


class MultiScaleFeatureExtraction(nn.Module):
    """
    MFE: 多尺度特征提取模块 (Multi-scale Feature Extraction Module)
    并行处理不同尺度的patch，捕捉短时、中时、长时依赖关系
    短时: patch_size=4  (局部细粒度模式)
    中时: patch_size=16 (中等周期模式)
    长时: patch_size=48 (长程依赖)
    """

    def __init__(self, d_model, n_heads, seq_len, dropout=0.1, factor=5):
        super().__init__()

        # 根据序列长度自适应设置patch大小
        patch_configs = self._get_patch_configs(seq_len)

        self.scale_blocks = nn.ModuleList([
            ScaleBlock(
                d_model=d_model,
                n_heads=n_heads,
                patch_size=cfg['patch_size'],
                stride=cfg['stride'],
                dropout=dropout,
                factor=factor,
            )
            for cfg in patch_configs
        ])

        # 多尺度特征融合
        self.scale_weights = nn.Parameter(
            torch.ones(len(patch_configs)) / len(patch_configs)
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def _get_patch_configs(self, seq_len):
        """根据序列长度自适应设置多尺度patch配置"""
        if seq_len <= 48:
            return [
                {'patch_size': 4, 'stride': 2},
                {'patch_size': 8, 'stride': 4},
            ]
        elif seq_len <= 192:
            return [
                {'patch_size': 4,  'stride': 2},
                {'patch_size': 16, 'stride': 8},
                {'patch_size': 32, 'stride': 16},
            ]
        else:
            return [
                {'patch_size': 8,  'stride': 4},
                {'patch_size': 16, 'stride': 8},
                {'patch_size': 48, 'stride': 24},
            ]

    def forward(self, x):
        """
        x: (B, T, d_model)
        Returns: (B, T, d_model)
        """
        # 各尺度并行特征提取
        scale_outputs = [block(x) for block in self.scale_blocks]  # 每个: (B, T, d_model)

        # 加权融合
        weights = F.softmax(self.scale_weights, dim=0)
        fused = sum(w * out for w, out in zip(weights, scale_outputs))

        # FFN增强 + 残差
        out = self.norm(x + self.fusion(fused))
        return out
