"""
消融实验模型变体
每次去掉一个创新模块，其余保持不变，量化各模块贡献。

变体列表：
  - TSTransformer_woLSAM  : 用标准多头注意力替换LSAM
  - TSTransformer_woATSD  : 去掉ATSD分解，直接对原始嵌入编码
  - TSTransformer_woMFE   : 去掉多尺度特征提取
  - TSTransformer_woFEM   : 去掉小波特征增强
  - TSTransformer_woTPE   : 仅用标准正弦余弦位置编码（去掉时间感知部分）
  - NR-TS的消融在训练脚本中控制（noise_std=0, mask_ratio=0）

修复说明：
  所有变体现与完整模型对齐，统一使用 PatchEmbedding + RevIN，
  pred_head 输入维度为 n_patches 而非 seq_len。
"""

import torch
import torch.nn as nn

from layers.embedding import PositionalEmbedding
from layers.attention import EncoderLayer
from layers.decomp import AdaptiveTimeSeriesDecomposition
from layers.multi_scale import MultiScaleFeatureExtraction
from layers.wavelet import FeatureEnhancementModule
from layers.patch_embed import PatchEmbedding
from layers.revin import RevIN
from models.TSTransformer import Encoder


def _patch_params(seq_len):
    """与 TSTransformer 保持一致的 patch 参数"""
    patch_size = 8 if seq_len <= 96 else 16
    stride = 4 if seq_len <= 96 else 8
    n_patches = PatchEmbedding.n_patches(seq_len, patch_size, stride)
    return patch_size, stride, n_patches


# ---------------------------------------------------------------------------
# 辅助：标准多头注意力版 EncoderLayer（用于 w/o LSAM 变体）
# ---------------------------------------------------------------------------
class StandardEncoderLayer(nn.Module):
    """用 PyTorch 内置 nn.MultiheadAttention 替换 LSAM"""

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_mask=None):
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x, None


# ---------------------------------------------------------------------------
# 辅助：wo_TPE 专用 Patch 嵌入（切 patch + 标准正弦 PE，不用 TPE）
# ---------------------------------------------------------------------------
class PatchEmbedding_noTPE(nn.Module):
    """Patch 切分 + value projection + 标准正弦余弦 PE（替换 TemporalAwarePositionalEncoding）"""

    def __init__(self, d_model, patch_size, stride, enc_in=1, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.enc_in = enc_in
        self.value_proj = nn.Linear(patch_size * enc_in, d_model)
        self.pos_embed = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mark=None):
        B, T, C = x.shape
        x_patch = x.permute(0, 2, 1).unfold(2, self.patch_size, self.stride).contiguous()
        N = x_patch.size(2)
        x_patch = x_patch.permute(0, 2, 1, 3).reshape(B, N, C * self.patch_size)
        x_emb = self.value_proj(x_patch)
        return self.dropout(x_emb + self.pos_embed(x_emb))


# ---------------------------------------------------------------------------
# w/o LSAM：DecompositionEncoder 使用标准 MultiHeadAttention
# ---------------------------------------------------------------------------
class DecompositionEncoder_woLSAM(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, n_patches, dropout=0.1):
        super().__init__()
        self.decomp = AdaptiveTimeSeriesDecomposition(d_model)

        self.seasonal_encoder = nn.ModuleList(
            [StandardEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.seasonal_norm = nn.LayerNorm(d_model)

        self.trend_encoder = nn.ModuleList(
            [StandardEncoderLayer(d_model, n_heads, d_ff, dropout)
             for _ in range(max(1, n_layers // 2))]
        )
        self.trend_norm = nn.LayerNorm(d_model)

        self.mfe = MultiScaleFeatureExtraction(d_model, n_heads, n_patches, dropout)
        self.fem = FeatureEnhancementModule(d_model, levels=3, dropout=dropout)

        self.residual_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        seasonal, trend, residual = self.decomp(x)

        s_enc = seasonal
        for layer in self.seasonal_encoder:
            s_enc, _ = layer(s_enc)
        s_enc = self.seasonal_norm(s_enc)
        s_enc = self.mfe(s_enc)
        s_enc = self.fem(s_enc)

        t_enc = trend
        for layer in self.trend_encoder:
            t_enc, _ = layer(t_enc)
        t_enc = self.trend_norm(t_enc)

        r_enc = self.residual_proj(residual)

        fused = torch.cat([s_enc, t_enc, r_enc], dim=-1)
        out = self.norm(x + self.fusion(fused))
        return out, []


# ---------------------------------------------------------------------------
# w/o ATSD：不做分解，直接对整体嵌入用 LSAM 编码
# ---------------------------------------------------------------------------
class DecompositionEncoder_woATSD(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, n_patches,
                 factor=5, dropout=0.1, output_attention=False):
        super().__init__()
        self.encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(n_layers)],
            norm_layer=nn.LayerNorm(d_model)
        )
        self.mfe = MultiScaleFeatureExtraction(d_model, n_heads, n_patches, dropout, factor)
        self.fem = FeatureEnhancementModule(d_model, levels=3, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        enc_out, attns = self.encoder(x, attn_mask)
        enc_out = self.mfe(enc_out)
        enc_out = self.fem(enc_out)
        out = self.norm(x + enc_out)
        return out, attns


# ---------------------------------------------------------------------------
# w/o MFE：DecompositionEncoder 去掉多尺度特征提取
# ---------------------------------------------------------------------------
class DecompositionEncoder_woMFE(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, n_patches,
                 factor=5, dropout=0.1, output_attention=False):
        super().__init__()
        self.decomp = AdaptiveTimeSeriesDecomposition(d_model)

        self.seasonal_encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(n_layers)],
            norm_layer=nn.LayerNorm(d_model)
        )
        self.trend_encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(max(1, n_layers // 2))],
            norm_layer=nn.LayerNorm(d_model)
        )
        self.fem = FeatureEnhancementModule(d_model, levels=3, dropout=dropout)

        self.residual_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        seasonal, trend, residual = self.decomp(x)

        s_enc, s_attns = self.seasonal_encoder(seasonal, attn_mask)
        s_enc = self.fem(s_enc)

        t_enc, _ = self.trend_encoder(trend, attn_mask)
        r_enc = self.residual_proj(residual)

        fused = torch.cat([s_enc, t_enc, r_enc], dim=-1)
        out = self.norm(x + self.fusion(fused))
        return out, s_attns


# ---------------------------------------------------------------------------
# w/o FEM：DecompositionEncoder 去掉小波特征增强
# ---------------------------------------------------------------------------
class DecompositionEncoder_woFEM(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers, n_patches,
                 factor=5, dropout=0.1, output_attention=False):
        super().__init__()
        self.decomp = AdaptiveTimeSeriesDecomposition(d_model)

        self.seasonal_encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(n_layers)],
            norm_layer=nn.LayerNorm(d_model)
        )
        self.trend_encoder = Encoder(
            [EncoderLayer(d_model, n_heads, d_ff, factor, dropout, output_attention)
             for _ in range(max(1, n_layers // 2))],
            norm_layer=nn.LayerNorm(d_model)
        )
        self.mfe = MultiScaleFeatureExtraction(d_model, n_heads, n_patches, dropout, factor)

        self.residual_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        seasonal, trend, residual = self.decomp(x)

        s_enc, s_attns = self.seasonal_encoder(seasonal, attn_mask)
        s_enc = self.mfe(s_enc)

        t_enc, _ = self.trend_encoder(trend, attn_mask)
        r_enc = self.residual_proj(residual)

        fused = torch.cat([s_enc, t_enc, r_enc], dim=-1)
        out = self.norm(x + self.fusion(fused))
        return out, s_attns


# ---------------------------------------------------------------------------
# 消融变体基类：与 TSTransformer 对齐（PatchEmbedding + RevIN + n_patches pred_head）
# ---------------------------------------------------------------------------
class _AblationBase(nn.Module):
    """
    所有消融变体的基类，与完整模型 TSTransformer 保持相同的输入处理：
    - RevIN 可逆实例归一化
    - PatchEmbedding（或 wo_TPE 时使用 PatchEmbedding_noTPE）
    - pred_head 输入维度为 n_patches
    """

    def __init__(self, configs, encoder, use_tpe=True):
        super().__init__()
        self.pred_len = configs.pred_len

        patch_size, stride, n_patches = _patch_params(configs.seq_len)

        self.revin = RevIN(configs.enc_in)

        if use_tpe:
            self.enc_embedding = PatchEmbedding(
                d_model=configs.d_model,
                patch_size=patch_size,
                stride=stride,
                enc_in=configs.enc_in,
                freq=configs.freq,
                dropout=configs.dropout,
            )
        else:
            self.enc_embedding = PatchEmbedding_noTPE(
                d_model=configs.d_model,
                patch_size=patch_size,
                stride=stride,
                enc_in=configs.enc_in,
                dropout=configs.dropout,
            )

        self.encoder = encoder
        self.pred_head = nn.Linear(n_patches, configs.pred_len)
        self.projection = nn.Linear(configs.d_model, configs.c_out)

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None, **kwargs):
        x_enc = self.revin(x_enc, 'norm')
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out)
        enc_out = enc_out.permute(0, 2, 1)
        pred_out = self.pred_head(enc_out).permute(0, 2, 1)
        out = self.projection(pred_out)
        out = self.revin(out, 'denorm')
        return out, None


# ---------------------------------------------------------------------------
# 各消融变体（仅替换对应模块，其余与完整模型一致）
# ---------------------------------------------------------------------------

class TSTransformer_woLSAM(_AblationBase):
    def __init__(self, configs):
        _, _, n_patches = _patch_params(configs.seq_len)
        encoder = DecompositionEncoder_woLSAM(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            n_patches=n_patches,
            dropout=configs.dropout,
        )
        super().__init__(configs, encoder)


class TSTransformer_woATSD(_AblationBase):
    def __init__(self, configs):
        _, _, n_patches = _patch_params(configs.seq_len)
        encoder = DecompositionEncoder_woATSD(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            n_patches=n_patches,
            factor=configs.factor,
            dropout=configs.dropout,
            output_attention=configs.output_attention,
        )
        super().__init__(configs, encoder)


class TSTransformer_woMFE(_AblationBase):
    def __init__(self, configs):
        _, _, n_patches = _patch_params(configs.seq_len)
        encoder = DecompositionEncoder_woMFE(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            n_patches=n_patches,
            factor=configs.factor,
            dropout=configs.dropout,
            output_attention=configs.output_attention,
        )
        super().__init__(configs, encoder)


class TSTransformer_woFEM(_AblationBase):
    def __init__(self, configs):
        _, _, n_patches = _patch_params(configs.seq_len)
        encoder = DecompositionEncoder_woFEM(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            n_patches=n_patches,
            factor=configs.factor,
            dropout=configs.dropout,
            output_attention=configs.output_attention,
        )
        super().__init__(configs, encoder)


class TSTransformer_woTPE(_AblationBase):
    def __init__(self, configs):
        from models.TSTransformer import DecompositionEncoder
        _, _, n_patches = _patch_params(configs.seq_len)
        encoder = DecompositionEncoder(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            seq_len=n_patches,
            factor=configs.factor,
            dropout=configs.dropout,
            output_attention=configs.output_attention,
        )
        super().__init__(configs, encoder, use_tpe=False)


# 模型名称 -> 类的映射（方便统一调用）
ABLATION_MODELS = {
    'Full':    None,                  # 使用原始 TSTransformer
    'wo_LSAM': TSTransformer_woLSAM,
    'wo_ATSD': TSTransformer_woATSD,
    'wo_MFE':  TSTransformer_woMFE,
    'wo_FEM':  TSTransformer_woFEM,
    'wo_TPE':  TSTransformer_woTPE,
    'wo_NRTS': None,                  # 与 Full 相同模型，只改训练策略
}
