import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalization (Kim et al., ICLR 2022)
    在输入端对每个实例做均值/方差归一化，输出端反归一化，
    解决时间序列的分布漂移（非平稳性）问题。
    """

    def __init__(self, num_features, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias   = nn.Parameter(torch.zeros(num_features))
        self.mean = None
        self.std  = None

    def forward(self, x, mode):
        """
        x: (B, T, C)
        mode: 'norm' 归一化  /  'denorm' 反归一化
        """
        if mode == 'norm':
            self.mean = x.mean(dim=1, keepdim=True).detach()   # (B, 1, C)
            self.std  = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            x = (x - self.mean) / self.std
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self.std + self.mean
        return x
