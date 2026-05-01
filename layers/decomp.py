import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAvg(nn.Module):
    """移动平均分解：提取趋势项"""

    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: (B, T, C)
        # 两端填充以保持序列长度
        front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_pad = torch.cat([front, x, end], dim=1)  # (B, T+pad, C)
        x_pad = x_pad.permute(0, 2, 1)             # (B, C, T+pad)
        trend = self.avg(x_pad).permute(0, 2, 1)   # (B, T, C)
        return trend


class SeriesDecomposition(nn.Module):
    """
    简单序列分解：趋势 + 季节残差
    trend = moving_average(x)
    seasonal = x - trend
    """

    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class AdaptiveTimeSeriesDecomposition(nn.Module):
    """
    ATSD: 自适应时间序列分解 (Adaptive Time Series Decomposition)
    改进的STL分解思路：将时间序列分解为趋势项、季节项和残差项
    使用多个不同核大小的移动平均自适应地捕捉不同时间尺度的趋势
    通过可学习权重融合多尺度趋势估计
    """

    def __init__(self, d_model, kernel_sizes=None):
        """
        Args:
            d_model: 特征维度
            kernel_sizes: 多个趋势核大小列表，默认[13, 25, 49]对应小时/天/周趋势
        """
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [13, 25, 49]

        self.decomps = nn.ModuleList([
            MovingAvg(k) for k in kernel_sizes
        ])

        # 可学习的多尺度趋势融合权重
        self.trend_weights = nn.Parameter(torch.ones(len(kernel_sizes)) / len(kernel_sizes))

        # 季节性增强：用1D卷积提取周期性模式
        self.seasonal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )

        # 残差估计网络
        self.residual_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        """
        Args:
            x: (B, T, C)
        Returns:
            seasonal: (B, T, C) 季节项
            trend: (B, T, C)   趋势项
            residual: (B, T, C) 残差项
        """
        # 多尺度趋势估计
        trends = [decomp(x) for decomp in self.decomps]  # 每个: (B, T, C)
        trends_stack = torch.stack(trends, dim=0)          # (K, B, T, C)

        # 归一化权重并加权融合
        weights = F.softmax(self.trend_weights, dim=0)     # (K,)
        trend = (weights.view(-1, 1, 1, 1) * trends_stack).sum(dim=0)  # (B, T, C)

        # 季节项 = 原始序列 - 趋势项，再用卷积增强
        seasonal_raw = x - trend
        seasonal_enhanced = self.seasonal_conv(
            seasonal_raw.permute(0, 2, 1)
        ).permute(0, 2, 1)                                 # (B, T, C)
        seasonal = seasonal_raw + 0.1 * seasonal_enhanced

        # 残差项 = 原始 - 趋势 - 季节（剩余噪声/随机分量）
        residual = x - trend - seasonal
        residual = self.residual_proj(residual)

        return seasonal, trend, residual
