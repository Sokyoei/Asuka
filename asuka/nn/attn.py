"""
Attention
"""

import torch
from torch import Tensor, nn


class SelfAttention(nn.Module):
    r"""
    Self-Attention 注意力机制

    $Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$

    Args:
        dim (int): 输入维度
        dk (int):
        dv (int):

    Example:
        >>> attn = SelfAttention(2, 2, 3)
        >>> x = torch.randn((1, 4, 2))
        >>> out = attn(x)
        >>> out.shape
        torch.Size([1, 4, 3])
    """

    def __init__(self, dim: int, dk: int, dv: int) -> None:
        super().__init__()
        self.scale = dk**-0.5  # 缩放因子
        self.q = nn.Linear(dim, dk)  # queries 查询
        self.k = nn.Linear(dim, dk)  # keys    关键词
        self.v = nn.Linear(dim, dv)  # values  值

    def forward(self, x: Tensor):
        # [N, L, dim]

        q: Tensor = self.q(x)  # [N, L, dk]
        k: Tensor = self.k(x)  # [N, L, dk]
        v: Tensor = self.v(x)  # [N, L, dv]

        # [N，L, dk] @ [N, dk, L] -> [N, L, L]
        # 注意力矩阵
        attn: Tensor = (q @ k.transpose(-2, -1)) * self.scale  # 计算相似度
        attn = attn.softmax(dim=-1)  # 归一化
        # [N, L, L] @ [N, L, dv] -> [N, L, dv]
        out = attn @ v  # 加权求和
        # [N, L, dv]
        return out


class MultiHeadAttention(nn.Module):
    r"""
    多头注意力机制

    $MultiHead(Q, K, V) = Concat(head_1, ..., head_H)W^O$<br>
    $head_i = softmax(\frac{QW^Q_i(KW^K_i)^T)}{\sqrt{d_k}})VW^V_i$

    Args:
        dim: 输入/输出维度
        n_head: 头数
        dk: 每个头的 Q/K 维度
        dv: 每个头的 V 维度

    Example:
        >>> model = MultiHeadAttention(16, 2, 8, 8)
        >>> x = torch.randn(1, 5, 16)
        >>> out = model(x)
        >>> out.shape
        torch.Size([1, 5, 16])
    """

    def __init__(self, dim: int, n_head: int, dk: int, dv: int) -> None:
        super().__init__()
        self.n_head = n_head  # 注意力头个数
        self.dk = dk
        self.dv = dv

        self.scale = dk**-0.5  # 缩放因子

        self.q = nn.Linear(dim, n_head * dk)
        self.k = nn.Linear(dim, n_head * dk)
        self.v = nn.Linear(dim, n_head * dv)

        self.out_proj = nn.Linear(n_head * dv, dim)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        mask: Tensor | None = None,  # dtype=torch.bool; True=保留，可广播到 [N, H, Lq, Lk]
    ) -> Tensor:
        if key is None:
            key = query
        if value is None:
            value = key

        batch_size, Lq = query.shape[:2]
        Lk = key.shape[1]

        q: Tensor = self.q(query)  # [N, Lq, n_head * dk]
        k: Tensor = self.k(key)  # [N, Lk, n_head * dk]
        v: Tensor = self.v(value)  # [N, Lk, n_head * dv]

        # [N, L, dim] -> [N, L, n_head, dk] -> [N, n_head, L, dk]
        q = q.view(batch_size, Lq, self.n_head, self.dk).transpose(1, 2)
        k = k.view(batch_size, Lk, self.n_head, self.dk).transpose(1, 2)
        v = v.view(batch_size, Lk, self.n_head, self.dv).transpose(1, 2)

        attn: Tensor = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            # finfo.min 而非 -inf: 防止整行被 mask 时 softmax 出现 nan
            attn = attn.masked_fill(~mask, torch.finfo(attn.dtype).min)

        attn = attn.softmax(dim=-1)
        out = attn @ v

        # [N, n_head, L, dv] -> [N, L, n_head*dv]
        out = out.transpose(1, 2).contiguous().view(batch_size, Lq, self.n_head * self.dv)

        out = self.out_proj(out)
        return out
