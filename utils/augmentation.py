import torch
import numpy as np


class NoiseRobustTrainingStrategy:
    """
    NR-TS: 噪声鲁棒性训练策略 (Noise-Robust Training Strategy)
    在训练时对输入序列施加随机扰动，提高模型在噪声环境下的泛化能力
    """

    def __init__(self, noise_std=0.01, mask_ratio=0.05, jitter_sigma=0.03,
                 scaling_sigma=0.1, enabled=True):
        """
        Args:
            noise_std: 高斯噪声标准差
            mask_ratio: 随机遮盖比例
            jitter_sigma: 时间抖动标准差
            scaling_sigma: 幅度缩放标准差
            enabled: 是否启用（测试时关闭）
        """
        self.noise_std = noise_std
        self.mask_ratio = mask_ratio
        self.jitter_sigma = jitter_sigma
        self.scaling_sigma = scaling_sigma
        self.enabled = enabled

    def __call__(self, x):
        """
        Args:
            x: (B, T, C) 输入序列
        Returns:
            x_aug: 增强后的序列
        """
        if not self.enabled:
            return x

        x_aug = x.clone()

        # 1. 加性高斯噪声
        if self.noise_std > 0:
            noise = torch.randn_like(x_aug) * self.noise_std
            x_aug = x_aug + noise

        # 2. 随机幅度缩放（每个样本独立）
        if self.scaling_sigma > 0:
            scale = 1 + torch.randn(x_aug.size(0), 1, x_aug.size(2),
                                    device=x_aug.device) * self.scaling_sigma
            x_aug = x_aug * scale

        # 3. 随机时间步遮盖（用均值填充）
        if self.mask_ratio > 0:
            B, T, C = x_aug.shape
            mask_len = max(1, int(T * self.mask_ratio))
            for b in range(B):
                start = torch.randint(0, T - mask_len + 1, (1,)).item()
                # 用周围均值填充而非零（更自然的噪声）
                mean_val = x_aug[b].mean(dim=0, keepdim=True)
                x_aug[b, start:start + mask_len, :] = mean_val

        return x_aug

    def set_enabled(self, enabled):
        self.enabled = enabled
