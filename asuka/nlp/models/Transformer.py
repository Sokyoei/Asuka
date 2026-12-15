"""
Transformer 模型实现：位置编码、编码器/解码器层与 mask 构造。
"""

import copy
import math

import torch
from torch import Tensor, nn

from .MultiHeadAttention import MultiHeadAttention


class PositionalEncoding(nn.Module):
    """正弦余弦位置编码，按位置加到输入嵌入上。

    偶数维使用 sin, 奇数维使用 cos; 编码矩阵固定，不参与训练。

    Args:
        d_model (int): 词嵌入维度，必须为偶数。
        dropout (float, optional): 位置编码叠加后的 dropout 概率。Defaults to 0.1.
        max_len (int, optional): 预计算位置编码的最大序列长度。Defaults to 5000.

    Attributes:
        pe (Tensor): 位置编码矩阵 [1, max_len, d_model]
    """

    pe: Tensor  # 通过 self.register_buffer 动态注册

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sinusoidal PE"

        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)  # [L, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2)  # [0, 2, 4, ..., d_model-2] 偶数维下标
            * (-torch.log(torch.tensor(10000.0)) / d_model)  # $-\frac{\ln10000}{d_{model}}$
        )
        pe = torch.zeros(1, max_len, d_model)  # [1, L, d_model]
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # 固定参数，不训练

    def forward(self, x: Tensor) -> Tensor:
        # [N, L, d_model]
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class FeedForward(nn.Module):
    """逐位置前馈网络：Linear -> GELU -> Linear.

    Args:
        d_model: 输入和输出维度。
        dim_feedforward: 隐层维度。
        dropout: 隐层之后的 dropout 概率。Defaults to 0.1.
    """

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """单层编码器：Pre-LN 自注意力 + Pre-LN 逐位置前馈网络。

    Args:
        d_model: 模型维度。
        nhead: 注意力头数。
        dk: 每个头的 Q/K 维度。
        dv: 每个头的 V 维度。
        dim_feedforward: FFN 隐层维度。
        dropout: dropout 概率。Defaults to 0.1.
    """

    def __init__(self, d_model, nhead, dk, dv, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dk, dv)
        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, src_mask: Tensor | None = None) -> Tensor:
        x = x + self.dropout1(self.self_attn(self.norm1(x), mask=src_mask))
        x = x + self.dropout2(self.ff(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    """单层解码器：masked self-attn、cross-attn、FFN，全部使用 Pre-LN.

    Args:
        d_model: 模型维度。
        nhead: 注意力头数。
        dk: 每个头的 Q/K 维度。
        dv: 每个头的 V 维度。
        dim_feedforward: FFN 隐层维度。
        dropout: dropout 概率。Defaults to 0.1.
    """

    def __init__(self, d_model, nhead, dk, dv, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dk, dv)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dk, dv)
        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, memory: Tensor, tgt_mask: Tensor | None = None, memory_mask: Tensor | None = None
    ) -> Tensor:
        # 1. masked self-attention
        x = x + self.dropout1(self.self_attn(self.norm1(x), mask=tgt_mask))
        # 2. cross-attention: Q 来自 decoder, K/V 来自 encoder memory
        x = x + self.dropout2(self.cross_attn(self.norm2(x), memory, memory, mask=memory_mask))
        # 3. FFN
        x = x + self.dropout3(self.ff(self.norm3(x)))
        return x


class Encoder(nn.Module):
    """堆叠 num_layers 个 EncoderLayer, 并在末尾做 LayerNorm.

    Args:
        layer: 用于深拷贝的编码器层模板。
        num_layers: 编码器层数。
        d_model: 模型维度，用于末尾的 LayerNorm.
    """

    def __init__(self, layer: EncoderLayer, num_layers: int, d_model: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    """堆叠 num_layers 个 DecoderLayer, 并在末尾做 LayerNorm.

    Args:
        layer: 用于深拷贝的解码器层模板。
        num_layers: 解码器层数。
        d_model: 模型维度，用于末尾的 LayerNorm。
    """

    def __init__(self, layer: DecoderLayer, num_layers: int, d_model: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None) -> Tensor:
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        return self.norm(x)


class Transformer(nn.Module):
    """
    Args:
        vocab_size: 词表大小，src 和 tgt 共用。
        d_model: 模型维度。
        nhead: 注意力头数，必须整除 d_model.
        num_encoder_layers: encoder 层数。
        num_decoder_layers: decoder 层数。
        dim_feedforward: FFN 隐层维度，通常为 4 * d_model.
        dropout: 通用 dropout 概率。Defaults to 0.1.
        max_len: 位置编码最大序列长度。Defaults to 5000.
        pad_idx: padding token 的 id。Defaults to 0.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = 0,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.pad_idx = pad_idx
        dk = dv = d_model // nhead

        # 1. 词嵌入
        self.encoder_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.decoder_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)

        # 2. 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)
        self.pos_decoder = PositionalEncoding(d_model, dropout, max_len)

        # 3. Encoder / Decoder 堆叠
        enc_layer = EncoderLayer(d_model, nhead, dk, dv, dim_feedforward, dropout)
        dec_layer = DecoderLayer(d_model, nhead, dk, dv, dim_feedforward, dropout)
        self.encoder = Encoder(enc_layer, num_encoder_layers, d_model)
        self.decoder = Decoder(dec_layer, num_decoder_layers, d_model)

        # 4. 输出层
        self.fc = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.encoder_embedding.weight[self.pad_idx].zero_()
            self.decoder_embedding.weight[self.pad_idx].zero_()

    def _src_mask(self, src: Tensor) -> Tensor:
        # [N, Ls] -> [N, 1, 1, Ls], True=保留；用于 encoder self-attn 和 decoder cross-attn.
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def _tgt_mask(self, tgt: Tensor) -> Tensor:
        # [N, Lt] -> [N, 1, Lt, Lt], True=保留；causal & padding.
        # tgt 训练时是右移一位的输入（含 <bos>, 不含最后一个 token）
        _N, L = tgt.shape
        pad = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)  # [N, 1, 1, L]
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=tgt.device))[None, None]  # [1, 1, L, L]
        return pad & causal

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        src_mask = self._src_mask(src)  # [N, 1, 1, Ls]
        tgt_mask = self._tgt_mask(tgt)  # [N, 1, Lt, Lt]

        # 词嵌入 × sqrt(d_model), 再叠加位置编码
        src_emb = self.pos_encoder(self.encoder_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_decoder(self.decoder_embedding(tgt) * math.sqrt(self.d_model))

        memory = self.encoder(src_emb, src_mask)  # [N, Ls, d]
        output = self.decoder(tgt_emb, memory, tgt_mask, src_mask)  # [N, Lt, d]
        return self.fc(output)  # [N, Lt, V]
