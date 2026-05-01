import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.embedding import DataEmbedding
from layers.attention import EncoderLayer, LightweightSparseAttention
from layers.decomp import AdaptiveTimeSeriesDecomposition, SeriesDecomposition
from layers.multi_scale import MultiScaleFeatureExtraction
from layers.wavelet import FeatureEnhancementModule
from layers.revin import RevIN
from layers.patch_embed import PatchEmbedding


class Encoder(nn.Module):
    """Transformer编码器：堆叠多层LSAM+MFE"""

    def __init__(self, encoder_layers, norm_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(encoder_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        for layer in self.layers:
            x, attn = layer(x, attn_mask)
            attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns


class DecompositionEncoder(nn.Module):
    """
    分解式编码器：分别对趋势项和季节项建模
    参考Autoformer的思路，但使用ATSD+LSAM
    """

    def __init__(self, d_model, n_heads, d_ff, n_layers, seq_len,
                 factor=5, dropout=0.1, output_attention=False):
        super().__init__()

        # 自适应分解
        self.decomp = AdaptiveTimeSeriesDecomposition(d_model)

        # 季节项编码器（捕捉周期性）
        self.seasonal_encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(n_layers)],
            norm_layer=nn.LayerNorm(d_model)
        )

        # 趋势项编码器（捕捉长程趋势）
        self.trend_encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(max(1, n_layers // 2))],
            norm_layer=nn.LayerNorm(d_model)
        )

        # 多尺度特征提取
        self.mfe = MultiScaleFeatureExtraction(d_model, n_heads, seq_len, dropout, factor)

        # 特征增强（小波）
        self.fem = FeatureEnhancementModule(d_model, levels=3, dropout=dropout)

        # 残差项轻量处理
        self.residual_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 三路特征融合
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        """x: (B, T, d_model)"""
        # 分解
        seasonal, trend, residual = self.decomp(x)  # 各: (B, T, d_model)

        # 季节项：LSAM + 多尺度特征提取 + 小波增强
        s_enc, s_attns = self.seasonal_encoder(seasonal, attn_mask)
        s_enc = self.mfe(s_enc)
        s_enc = self.fem(s_enc)

        # 趋势项：轻量编码
        t_enc, _ = self.trend_encoder(trend, attn_mask)

        # 残差项：简单投影
        r_enc = self.residual_proj(residual)

        # 三路融合
        fused = torch.cat([s_enc, t_enc, r_enc], dim=-1)  # (B, T, 3*d_model)
        out = self.norm(x + self.fusion(fused))

        return out, s_attns


class TSTransformer(nn.Module):
    """
    TSTransformer: 改进型Transformer时间序列预测模型
    集成创新模块:
      - ATSD: 自适应时间序列分解（趋势/季节/残差三路建模）
      - LSAM: 轻量级稀疏自注意力（O(NlogN)复杂度）
      - MFE: 多尺度特征提取（短/中/长时依赖）
      - FEM: 小波特征增强（多尺度频域特征）
      - TPE: 时间感知位置编码（周期性特征融合）
    输入端改进:
      - RevIN: 可逆实例归一化（解决分布漂移）
      - Patch Embedding: patch级输入表示 + 通道独立（CI）处理
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len  = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in   = configs.enc_in
        self.c_out    = configs.c_out
        self.output_attention = configs.output_attention

        # Patch 参数（自适应）
        self.patch_size = 8  if configs.seq_len <= 96 else 16
        self.stride     = 4  if configs.seq_len <= 96 else 8
        self.n_patches  = PatchEmbedding.n_patches(
            configs.seq_len, self.patch_size, self.stride
        )

        # RevIN 实例归一化
        self.revin = RevIN(configs.enc_in)

        # Patch 嵌入（多通道统一处理）
        self.enc_embedding = PatchEmbedding(
            d_model=configs.d_model,
            patch_size=self.patch_size,
            stride=self.stride,
            enc_in=configs.enc_in,
            freq=configs.freq,
            dropout=configs.dropout,
        )

        # 分解式编码器（在 patch 序列上运行）
        self.encoder = DecompositionEncoder(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            seq_len=self.n_patches,
            factor=configs.factor,
            dropout=configs.dropout,
            output_attention=configs.output_attention,
        )

        # 时间维度映射：n_patches → pred_len
        self.pred_head = nn.Linear(self.n_patches, configs.pred_len)

        # 通道输出投影
        self.projection = nn.Linear(configs.d_model, configs.c_out)

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        """
        x_enc:      (B, seq_len, C)
        x_mark_enc: (B, seq_len, d_time)
        Returns:    (B, pred_len, C)
        """
        B, T, C = x_enc.shape

        # 1. RevIN 归一化
        x_enc = self.revin(x_enc, 'norm')                        # (B, T, C)

        # 2. Patch 嵌入: (B, T, C) → (B, N_patches, d_model)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)

        # 3. 分解式编码（ATSD + LSAM + MFE + FEM + TPE）
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)
        # enc_out: (B, N_patches, d_model)

        # 4. 时间维映射: N_patches → pred_len
        enc_out  = enc_out.permute(0, 2, 1)       # (B, d_model, N_patches)
        pred_out = self.pred_head(enc_out)         # (B, d_model, pred_len)
        pred_out = pred_out.permute(0, 2, 1)       # (B, pred_len, d_model)

        # 5. 通道输出投影
        out = self.projection(pred_out)            # (B, pred_len, C)

        # 6. RevIN 反归一化
        out = self.revin(out, 'denorm')            # (B, pred_len, C)

        if self.output_attention:
            return out, attns
        return out, None
