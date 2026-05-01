import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class HaarWaveletTransform(nn.Module):
    """
    离散Haar小波变换：将信号分解为近似分量和细节分量
    不依赖PyWavelets库，使用PyTorch实现可微分的小波变换
    """

    def forward(self, x):
        """
        x: (B, T, C)
        Returns:
            approx: (B, T//2, C) 低频近似（趋势）
            detail: (B, T//2, C) 高频细节（变化）
        """
        # 确保T为偶数
        T = x.size(1)
        if T % 2 != 0:
            x = x[:, :-1, :]

        even = x[:, 0::2, :]  # (B, T//2, C)
        odd = x[:, 1::2, :]   # (B, T//2, C)

        approx = (even + odd) / 2.0   # 低频近似
        detail = (even - odd) / 2.0   # 高频细节
        return approx, detail

    def inverse(self, approx, detail):
        """逆小波变换：重建信号"""
        even = approx + detail
        odd = approx - detail
        # 交叉排列
        B, T_half, C = approx.shape
        out = torch.zeros(B, T_half * 2, C, device=approx.device, dtype=approx.dtype)
        out[:, 0::2, :] = even
        out[:, 1::2, :] = odd
        return out


class FeatureEnhancementModule(nn.Module):
    """
    FEM: 特征增强模块 (Feature Enhancement Module)
    使用多级小波变换提取时间序列的多尺度特征
    低频分量 → 捕捉趋势和慢变化
    高频分量 → 捕捉快速波动和突变
    """

    def __init__(self, d_model, levels=3, dropout=0.1):
        """
        Args:
            d_model: 特征维度
            levels: 小波分解级数（越多捕捉越粗粒度的趋势）
        """
        super().__init__()
        self.levels = levels
        self.wavelet = HaarWaveletTransform()

        # 各级系数的特征投影（近似 + 各级细节）
        self.approx_proj = nn.Linear(d_model, d_model)
        self.detail_projs = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(levels)
        ])

        # 多尺度特征融合
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * (levels + 1), d_model),
            nn.Sigmoid()
        )
        self.fusion_value = nn.Sequential(
            nn.Linear(d_model * (levels + 1), d_model),
            nn.GELU()
        )

        # 输出投影
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (B, T, C)
        Returns:
            enhanced: (B, T, C)
        """
        B, T, C = x.shape
        details = []
        approx = x

        # 多级小波分解
        for lvl in range(self.levels):
            if approx.size(1) < 2:
                break
            approx, detail = self.wavelet(approx)
            # 将细节插值回原始长度
            detail_full = F.interpolate(
                detail.permute(0, 2, 1),
                size=T, mode='linear', align_corners=False
            ).permute(0, 2, 1)
            details.append(self.detail_projs[lvl](detail_full))

        # 近似分量插值回原始长度
        approx_full = F.interpolate(
            approx.permute(0, 2, 1),
            size=T, mode='linear', align_corners=False
        ).permute(0, 2, 1)
        approx_feat = self.approx_proj(approx_full)

        # 补充缺失的细节层（当序列太短无法分解所有级别时）
        while len(details) < self.levels:
            details.append(torch.zeros_like(approx_feat))

        # 融合所有尺度特征
        all_feats = torch.cat([approx_feat] + details, dim=-1)  # (B, T, C*(levels+1))
        gate = self.fusion_gate(all_feats)      # (B, T, C)
        value = self.fusion_value(all_feats)    # (B, T, C)
        enhanced = gate * value                  # 门控融合

        # 残差连接
        out = self.norm(x + self.dropout(self.out_proj(enhanced)))
        return out
