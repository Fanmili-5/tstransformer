import torch
import torch.nn as nn
from layers.embedding import TemporalAwarePositionalEncoding


class PatchEmbedding(nn.Module):
    """
    Patch-based 输入嵌入，多通道统一处理。
    输入 (B, T, C)，沿时间维切 patch，展平为 (patch_size × C)，
    线性投影到 d_model，再加 TPE 时间感知位置编码。
    """

    def __init__(self, d_model, patch_size, stride, enc_in=1, freq='h', dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.stride     = stride
        self.enc_in     = enc_in
        self.value_proj = nn.Linear(patch_size * enc_in, d_model)
        self.position_encoding = TemporalAwarePositionalEncoding(d_model, freq, dropout)

    @staticmethod
    def n_patches(seq_len, patch_size, stride):
        return (seq_len - patch_size) // stride + 1

    def forward(self, x, x_mark=None):
        """
        x:      (B, T, C)
        x_mark: (B, T, d_time) 或 None
        Returns: (B, N_patches, d_model)
        """
        B, T, C = x.shape

        # (B, T, C) → (B, C, T) → unfold → (B, C, N_patches, patch_size)
        x_patch = x.permute(0, 2, 1).unfold(2, self.patch_size, self.stride).contiguous()
        N = x_patch.size(2)

        # (B, C, N, P) → (B, N, C, P) → (B, N, C*P)
        x_patch = x_patch.permute(0, 2, 1, 3).reshape(B, N, C * self.patch_size)

        x_emb = self.value_proj(x_patch)  # (B, N_patches, d_model)

        if x_mark is not None:
            idx = torch.arange(N, device=x.device) * self.stride
            mark_patch = x_mark[:, idx, :]  # (B, N_patches, d_time)
        else:
            mark_patch = None

        x_emb = self.position_encoding(x_emb, mark_patch)
        return x_emb
