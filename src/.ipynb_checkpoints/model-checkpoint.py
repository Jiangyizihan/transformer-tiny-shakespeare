import torch
import torch.nn as nn
from .modules import (
    SinusoidalPositionalEncoding,
    LearnedPositionalEmbedding,
    EncoderLayer,
    DecoderLayer,
)

class Encoder(nn.Module):
    """
    Encoder: 词嵌入 + (可选)位置编码 + N 层 EncoderLayer + LayerNorm
    位置编码: sinusoidal | learned | none | rope
    说明: RoPE 由注意力层内部处理, 这里不再相加位置向量。
    """
    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        d_ff,
        num_layers,
        dropout=0.1,
        max_len=512,
        posenc: str = "sinusoidal",
        rope: bool = False,
        **kwargs,  # 兼容 train.py 传入的消融开关, 先忽略
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)

        if posenc == "sinusoidal":
            self.posenc = SinusoidalPositionalEncoding(d_model, max_len)
        elif posenc == "learned":
            self.posenc = LearnedPositionalEmbedding(max_len, d_model)
        elif posenc in ("none", "rope"):
            self.posenc = None
        else:
            raise ValueError(f"Unknown positional encoding: {posenc}")

        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model,
                    n_heads,
                    d_ff,
                    dropout,
                    max_len=max_len,
                    rope=(posenc == "rope"),
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, src_key_padding_mask=None):
        x = self.embed(src)  # (B, Ls, D)
        if self.posenc is not None:
            x = self.posenc(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)
        return self.norm(x)


class Decoder(nn.Module):
    """
    Decoder: 词嵌入 + (可选)位置编码 + N 层 DecoderLayer + LayerNorm + 线性输出
    位置编码: sinusoidal | learned | none | rope
    说明: RoPE 由注意力层内部处理, 这里不再相加位置向量。
    """
    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        d_ff,
        num_layers,
        dropout=0.1,
        max_len=512,
        posenc: str = "sinusoidal",
        rope: bool = False,
        **kwargs,  # 兼容 train.py 传入的消融开关, 先忽略
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)

        if posenc == "sinusoidal":
            self.posenc = SinusoidalPositionalEncoding(d_model, max_len)
        elif posenc == "learned":
            self.posenc = LearnedPositionalEmbedding(max_len, d_model)
        elif posenc in ("none", "rope"):
            self.posenc = None
        else:
            raise ValueError(f"Unknown positional encoding: {posenc}")

        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    n_heads,
                    d_ff,
                    dropout,
                    max_len=max_len,
                    rope=(posenc == "rope"),
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        x = self.embed(tgt)  # (B, Lt, D)
        if self.posenc is not None:
            x = self.posenc(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(
                x,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        x = self.norm(x)
        logits = self.fc_out(x)  # (B, Lt, V)
        return logits


class TransformerSeq2Seq(nn.Module):
    """
    完整的 Encoder–Decoder Transformer
    参数:
      - posenc: 'sinusoidal' | 'learned' | 'none' | 'rope'
      - 其余通过 **kwargs 兼容传入 (如 disable_ffn 等), 但本文件不使用。
    """
    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        d_ff,
        num_encoder_layers,
        num_decoder_layers,
        dropout=0.1,
        max_len=512,
        posenc: str = "sinusoidal",
        **kwargs,  # 兼容 train.py 传入的消融开关, 先忽略
    ):
        super().__init__()
        rope = posenc == "rope"

        self.encoder = Encoder(
            vocab_size,
            d_model,
            n_heads,
            d_ff,
            num_encoder_layers,
            dropout,
            max_len,
            posenc,
            rope,
        )

        self.decoder = Decoder(
            vocab_size,
            d_model,
            n_heads,
            d_ff,
            num_decoder_layers,
            dropout,
            max_len,
            posenc,
            rope,
        )

    def forward(
        self,
        src,
        tgt,
        src_key_padding_mask=None,
        tgt_mask=None,
        tgt_key_padding_mask=None,
    ):
        memory = self.encoder(src, src_key_padding_mask=src_key_padding_mask)
        logits = self.decoder(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return logits
