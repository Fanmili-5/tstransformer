import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightSparseAttention(nn.Module):
    """
    LSAM: 轻量级稀疏自注意力机制 (Lightweight Self-Attention Mechanism)
    通过Top-k稀疏策略将计算复杂度从O(N²)降低至O(N·log N)
    每个query只关注最相关的k个key-value对
    """

    def __init__(self, d_model, n_heads, factor=5, dropout=0.1, output_attention=False):
        """
        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            factor: 稀疏因子，决定每个query关注的key数量 k=factor*log(L)
            dropout: dropout率
            output_attention: 是否输出注意力权重（用于可视化）
        """
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.factor = factor
        self.output_attention = output_attention
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def _sparse_attention(self, Q, K, V):
        """
        稀疏注意力计算：基于查询稀疏性度量选取Top-k个key
        Q: (B, H, L_Q, d_head)
        K: (B, H, L_K, d_head)
        V: (B, H, L_K, d_head)
        """
        B, H, L_Q, d = Q.shape
        L_K = K.size(2)

        # 计算每个query需要关注的key数量 k = factor * ceil(log(L_K))
        k = max(1, int(self.factor * math.ceil(math.log(L_K + 1))))
        k = min(k, L_K)

        # 计算完整的Q-K相似度用于稀疏性度量（仅采样u个query）
        u = max(1, int(self.factor * math.ceil(math.log(L_Q + 1))))
        u = min(u, L_Q)

        # 随机采样u个query计算稀疏性分数
        idx = torch.randperm(L_Q, device=Q.device)[:u]
        Q_sample = Q[:, :, idx, :]  # (B, H, u, d)

        # 计算稀疏性度量：max(QK^T) - mean(QK^T)
        scores_sample = torch.matmul(Q_sample, K.transpose(-2, -1)) * self.scale  # (B, H, u, L_K)
        M = scores_sample.max(dim=-1)[0] - scores_sample.mean(dim=-1)             # (B, H, u)

        # 选出稀疏性最高的top-u个query索引
        _, top_u_idx = M.topk(min(u, L_Q), dim=-1)  # (B, H, u)
        top_u_idx_expanded = top_u_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        Q_top = Q.gather(2, top_u_idx_expanded)       # (B, H, u, d)

        # 对选出的query计算完整注意力
        attn_scores = torch.matmul(Q_top, K.transpose(-2, -1)) * self.scale  # (B, H, u, L_K)
        attn_weights = self.dropout(F.softmax(attn_scores, dim=-1))           # (B, H, u, L_K)
        context_top = torch.matmul(attn_weights, V)                            # (B, H, u, d)

        # 用均值初始化输出，再填入计算结果
        context = V.mean(dim=2, keepdim=True).expand(-1, -1, L_Q, -1).clone()  # (B, H, L_Q, d)
        top_u_idx_fill = top_u_idx.unsqueeze(-1).expand_as(context_top)
        context.scatter_(2, top_u_idx_fill, context_top)

        if self.output_attention:
            # 构建完整注意力矩阵（稀疏，仅供可视化）
            attn_full = torch.zeros(B, H, L_Q, L_K, device=Q.device)
            top_u_idx_fill2 = top_u_idx.unsqueeze(-1).expand(-1, -1, -1, L_K)
            attn_full.scatter_(2, top_u_idx_fill2, attn_weights)
            return context, attn_full
        return context, None

    def forward(self, queries, keys, values, attn_mask=None):
        B, L_Q, _ = queries.shape
        B, L_K, _ = keys.shape

        # 多头投影
        Q = self.q_proj(queries).view(B, L_Q, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(keys).view(B, L_K, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(values).view(B, L_K, self.n_heads, self.d_head).transpose(1, 2)

        context, attn = self._sparse_attention(Q, K, V)

        # 拼接多头输出
        context = context.transpose(1, 2).contiguous().view(B, L_Q, self.d_model)
        out = self.out_proj(context)

        return out, attn


class AttentionLayer(nn.Module):
    """注意力层封装：支持LSAM或标准注意力"""

    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        self.inner_attention = attention
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, cross=None, attn_mask=None):
        """支持自注意力和交叉注意力"""
        if cross is None:
            out, attn = self.inner_attention(x, x, x, attn_mask)
        else:
            out, attn = self.inner_attention(x, cross, cross, attn_mask)
        return self.norm(x + out), attn


class EncoderLayer(nn.Module):
    """Transformer编码器层：LSAM + FFN"""

    def __init__(self, d_model, n_heads, d_ff=None, factor=5, dropout=0.1, output_attention=False):
        super().__init__()
        d_ff = d_ff or 4 * d_model

        self.attention = LightweightSparseAttention(
            d_model, n_heads, factor=factor, dropout=dropout,
            output_attention=output_attention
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
        # 自注意力 + 残差
        attn_out, attn_weights = self.attention(x, x, x, attn_mask)
        x = self.norm1(x + attn_out)
        # FFN + 残差
        x = self.norm2(x + self.ffn(x))
        return x, attn_weights
