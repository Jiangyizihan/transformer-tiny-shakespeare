\
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Positional Encodings ----------------

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        L = x.size(1)
        return x + self.pe[:, :L, :]

class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos_embed = nn.Embedding(max_len, d_model)

    def forward(self, x):
        B, L, D = x.shape
        pos = torch.arange(0, L, device=x.device).unsqueeze(0).expand(B, L)
        return x + self.pos_embed(pos)

# ---- RoPE (Rotary Positional Embedding) for Q/K ----

def rotate_half(x):
    x1 = x[..., :x.size(-1)//2]
    x2 = x[..., x.size(-1)//2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, freqs):
    # x: (B, heads, L, head_dim), freqs: (L, 1, head_dim)
    # head_dim must be even
    x_ = (x * freqs.cos()) + (rotate_half(x) * freqs.sin())
    return x_

def build_rope_freqs(head_dim, max_len, base=10000.0, device=None):
    # returns (L, 1, head_dim)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.einsum('i,j->ij', t, inv_freq)  # (L, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (L, head_dim)
    return emb.unsqueeze(1)  # (L, 1, head_dim)

# ---------------- Attention & FFN ----------------

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, max_len=512, rope=False):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rope = rope
        self.max_len = max_len
        if self.rope:
            # prebuild freqs buffer for max_len
            self.register_buffer('rope_freqs', build_rope_freqs(self.head_dim, max_len), persistent=False)

    def forward(self, q, k, v, attn_mask=None, key_padding_mask=None, use_causal_mask=False):
        B, Lq, _ = q.shape
        Bk, Lk, _ = k.shape
        q = self.q_proj(q).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, Lq, Dh)
        k = self.k_proj(k).view(Bk, Lk, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, Lk, Dh)
        v = self.v_proj(v).view(Bk, Lk, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, Lk, Dh)

        if self.rope:
            freqs = self.rope_freqs[:max(Lq, Lk), :, :]
            q = apply_rope(q, freqs[:Lq])
            k = apply_rope(k, freqs[:Lk])

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, Lq, Lk)

        if attn_mask is not None:
            # attn_mask: (Lq, Lk) with True for allowed
            scores = scores.masked_fill(~attn_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk) with True for valid positions
            mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,Lk) True where pad
            scores = scores.masked_fill(mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)  # (B, H, Lq, Dh)
        context = context.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        return self.out_proj(context)

class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.fc1(x))))

# ---------------- Encoder/Decoder Blocks ----------------

class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model, n_heads, d_ff, dropout=0.1, max_len=512, rope=False,
        disable_ffn: bool = False,
        disable_layernorm: bool = False,
        disable_residual_attn: bool = False,
        disable_residual_ffn: bool = False,
        layernorm_layout: str = "pre",   # "pre" | "post"
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, max_len=max_len, rope=rope)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.disable_ffn = disable_ffn
        self.disable_layernorm = disable_layernorm
        self.disable_residual_attn = disable_residual_attn
        self.disable_residual_ffn = disable_residual_ffn
        assert layernorm_layout in ("pre", "post")
        self.layernorm_layout = layernorm_layout

    def _maybe_ln(self, x, which):
        if self.disable_layernorm:
            return x
        return self.norm1(x) if which == 1 else self.norm2(x)

    def forward(self, x, src_key_padding_mask=None):
        if self.layernorm_layout == "pre":
            # Pre-LN
            x_norm = self._maybe_ln(x, which=1)
            a = self.self_attn(x_norm, x_norm, x_norm, attn_mask=None, key_padding_mask=src_key_padding_mask)
            x = (x + self.dropout(a)) if not self.disable_residual_attn else self.dropout(a)

            x_norm = self._maybe_ln(x, which=2)
            f = torch.zeros_like(x_norm) if self.disable_ffn else self.ffn(x_norm)
            x = (x + self.dropout(f)) if not self.disable_residual_ffn else self.dropout(f)
            return x
        else:
            # Post-LN
            a = self.self_attn(x, x, x, attn_mask=None, key_padding_mask=src_key_padding_mask)
            x = (x + self.dropout(a)) if not self.disable_residual_attn else self.dropout(a)
            x = self._maybe_ln(x, which=1)

            f = torch.zeros_like(x) if self.disable_ffn else self.ffn(x)
            x = (x + self.dropout(f)) if not self.disable_residual_ffn else self.dropout(f)
            x = self._maybe_ln(x, which=2)
            return x


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model, n_heads, d_ff, dropout=0.1, max_len=512, rope=False,
        disable_ffn: bool = False,
        disable_layernorm: bool = False,
        disable_residual_attn: bool = False,
        disable_residual_ffn: bool = False,
        layernorm_layout: str = "pre",
        disable_cross_attn: bool = False,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, max_len=max_len, rope=rope)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout, max_len=max_len, rope=False)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.disable_ffn = disable_ffn
        self.disable_layernorm = disable_layernorm
        self.disable_residual_attn = disable_residual_attn
        self.disable_residual_ffn = disable_residual_ffn
        self.disable_cross_attn = disable_cross_attn
        assert layernorm_layout in ("pre", "post")
        self.layernorm_layout = layernorm_layout

    def _maybe_ln(self, x, which):
        if self.disable_layernorm:
            return x
        return self.norm1(x) if which == 1 else (self.norm2(x) if which == 2 else self.norm3(x))

    def forward(self, x, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        if self.layernorm_layout == "pre":
            # masked self-attn
            x_norm = self._maybe_ln(x, which=1)
            a1 = self.self_attn(x_norm, x_norm, x_norm, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
            x = (x + self.dropout(a1)) if not self.disable_residual_attn else self.dropout(a1)
            # cross-attn
            x_norm = self._maybe_ln(x, which=2)
            if self.disable_cross_attn:
                a2 = torch.zeros_like(x_norm)
            else:
                a2 = self.cross_attn(x_norm, memory, memory, attn_mask=None, key_padding_mask=memory_key_padding_mask)
            x = (x + self.dropout(a2)) if not self.disable_residual_attn else self.dropout(a2)
            # ffn
            x_norm = self._maybe_ln(x, which=3)
            f = torch.zeros_like(x_norm) if self.disable_ffn else self.ffn(x_norm)
            x = (x + self.dropout(f)) if not self.disable_residual_ffn else self.dropout(f)
            return x
        else:
            # Post-LN
            a1 = self.self_attn(x, x, x, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
            x = (x + self.dropout(a1)) if not self.disable_residual_attn else self.dropout(a1)
            x = self._maybe_ln(x, which=1)

            if self.disable_cross_attn:
                a2 = torch.zeros_like(x)
            else:
                a2 = self.cross_attn(x, memory, memory, attn_mask=None, key_padding_mask=memory_key_padding_mask)
            x = (x + self.dropout(a2)) if not self.disable_residual_attn else self.dropout(a2)
            x = self._maybe_ln(x, which=2)

            f = torch.zeros_like(x) if self.disable_ffn else self.ffn(x)
            x = (x + self.dropout(f)) if not self.disable_residual_ffn else self.dropout(f)
            x = self._maybe_ln(x, which=3)
            return x

