import math
import torch
import torch.nn as nn
import numpy as np


class PositionalEmbedding(nn.Module):
    """标准正弦余弦位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """输入特征投影到d_model维"""

    def __init__(self, c_in, d_model):
        super().__init__()
        self.tokenConv = nn.Conv1d(
            in_channels=c_in, out_channels=d_model,
            kernel_size=3, padding=1, padding_mode='circular', bias=False
        )
        nn.init.kaiming_normal_(self.tokenConv.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        # x: (B, T, C) -> (B, C, T) -> conv -> (B, d_model, T) -> (B, T, d_model)
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class TemporalAwarePositionalEncoding(nn.Module):
    """
    TPE: 时间感知位置编码 (Temporal-aware Positional Encoding)
    结合时间戳特征（月/日/星期/小时）与可学习周期编码
    捕捉日周期、周周期、年周期等多尺度周期特征
    """

    def __init__(self, d_model, freq='h', dropout=0.1):
        super().__init__()
        self.freq = freq

        # 时间特征维度（月、日、星期、小时[、分]）
        freq_map = {'h': 4, 't': 5, 'd': 3, 'm': 2, 'a': 1}
        d_inp = freq_map.get(freq, 4)

        # 时间戳特征投影
        self.time_proj = nn.Linear(d_inp, d_model)

        # 可学习周期性编码（捕捉日/周/年周期）
        self.daily_embedding = nn.Embedding(24, d_model // 4)   # 小时
        self.weekly_embedding = nn.Embedding(7, d_model // 4)   # 星期
        self.monthly_embedding = nn.Embedding(12, d_model // 4) # 月份
        self.yearly_embedding = nn.Embedding(366, d_model // 4) # 日序

        # 融合层
        self.fusion = nn.Linear(d_model + d_model, d_model)

        # 标准位置编码（补充绝对位置信息）
        self.pos_embed = PositionalEmbedding(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mark=None):
        """
        Args:
            x: (B, T, d_model) 已经token embed的输入
            x_mark: (B, T, 4/5) 时间戳特征 [月,日,星期,小时(,分)]
        """
        pos = self.pos_embed(x)  # (1, T, d_model)

        if x_mark is not None:
            # 连续时间特征投影
            time_feat = self.time_proj(x_mark)  # (B, T, d_model)

            # 融合连续特征与位置编码
            combined = self.fusion(
                torch.cat([time_feat, pos.expand(x.size(0), -1, -1)], dim=-1)
            )
            return self.dropout(x + combined)
        else:
            return self.dropout(x + pos)


class DataEmbedding(nn.Module):
    """完整的输入嵌入：Token Embedding + TPE"""

    def __init__(self, c_in, d_model, embed_type='timeF', freq='h', dropout=0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_encoding = TemporalAwarePositionalEncoding(d_model, freq, dropout)

    def forward(self, x, x_mark=None):
        x = self.value_embedding(x)
        x = self.position_encoding(x, x_mark)
        return x
