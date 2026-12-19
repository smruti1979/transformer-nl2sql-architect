import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.model.attention import KVCache, MultiHeadAttention


@dataclass
class DecoderLayerCache:
    """Holds both self-attention and cross-attention KV caches for one decoder layer."""
    self_attn: Optional[KVCache] = None
    cross_attn: Optional[KVCache] = None


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional embeddings from 'Attention Is All You Need'.
    
    Supports an `offset` argument so autoregressive decoding steps receive the
    exact positional embedding for step `t` without recomputing earlier positions.
    """

    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, D]

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Args:
            x: [B, T, D]
            offset: Starting position index (used during KV-cached decoding)
        """
        seq_len = x.size(1)
        if offset + seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence position {offset + seq_len} exceeds max_len {self.pe.size(1)}"
            )
        x = x + self.pe[:, offset : offset + seq_len, :]
        return self.dropout(x)


class PositionwiseFeedForward(nn.Module):
    """Two-layer MLP applied identically to each token position."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),  # Swappable with nn.ReLU() for strict 2017 fidelity
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Transformer Encoder Block supporting both Pre-LN and Post-LN configurations."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            is_causal=False,
            is_cross_attention=False,
        )
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.norm_first:
            # Pre-LN: LayerNorm inside residual branch (modern training stability)
            attn_out, _, _ = self.self_attn(
                query=self.norm1(x),
                key_padding_mask=src_key_padding_mask,
            )
            x = x + self.dropout(attn_out)
            x = x + self.ffn(self.norm2(x))
        else:
            # Post-LN: Original 2017 Vaswani et al. formulation
            attn_out, _, _ = self.self_attn(
                query=x,
                key_padding_mask=src_key_padding_mask,
            )
            x = self.norm1(x + self.dropout(attn_out))
            x = self.norm2(x + self.ffn(x))
        return x


class DecoderLayer(nn.Module):
    """Transformer Decoder Block with Self-Attention, Cross-Attention, and KV-Caching."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            is_causal=True,
            is_cross_attention=False,
        )
        self.cross_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            is_causal=False,
            is_cross_attention=True,
        )
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _run_self_attn(
        self,
        x: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor],
        past_self_kv: Optional[KVCache],
        use_cache: bool,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        attn_out, present_self_kv, _ = self.self_attn(
            query=x,
            key_padding_mask=tgt_key_padding_mask,
            past_kv=past_self_kv,
            use_cache=use_cache,
        )
        return self.dropout(attn_out), present_self_kv

    def _run_cross_attn(
        self,
        x: torch.Tensor,
        encoder_out: Optional[torch.Tensor],
        src_key_padding_mask: Optional[torch.Tensor],
        past_cross_kv: Optional[KVCache],
        use_cache: bool,
        return_weights: bool,
    ) -> Tuple[torch.Tensor, Optional[KVCache], Optional[torch.Tensor]]:
        attn_out, present_cross_kv, cross_weights = self.cross_attn(
            query=x,
            key=encoder_out,
            value=encoder_out,
            key_padding_mask=src_key_padding_mask,
            past_kv=past_cross_kv,
            use_cache=use_cache,
            return_weights=return_weights,
        )
        return self.dropout(attn_out), present_cross_kv, cross_weights

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        past_cache: Optional[DecoderLayerCache] = None,
        use_cache: bool = False,
        return_cross_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[DecoderLayerCache], Optional[torch.Tensor]]:
        past_self = past_cache.self_attn if past_cache is not None else None
        past_cross = past_cache.cross_attn if past_cache is not None else None

        if self.norm_first:
            # 1. Causal Self-Attention
            sa_out, present_self = self._run_self_attn(
                self.norm1(x), tgt_key_padding_mask, past_self, use_cache
            )
            x = x + sa_out

            # 2. Encoder-Decoder Cross-Attention
            ca_out, present_cross, cross_weights = self._run_cross_attn(
                self.norm2(x),
                encoder_out,
                src_key_padding_mask,
                past_cross,
                use_cache,
                return_cross_weights,
            )
            x = x + ca_out

            # 3. Feed-Forward Network
            x = x + self.ffn(self.norm3(x))
        else:
            # Post-LN formulation
            sa_out, present_self = self._run_self_attn(
                x, tgt_key_padding_mask, past_self, use_cache
            )
            x = self.norm1(x + sa_out)

            ca_out, present_cross, cross_weights = self._run_cross_attn(
                x,
                encoder_out,
                src_key_padding_mask,
                past_cross,
                use_cache,
                return_cross_weights,
            )
            x = self.norm2(x + ca_out)
            x = self.norm3(x + self.ffn(x))

        present_cache = (
            DecoderLayerCache(self_attn=present_self, cross_attn=present_cross)
            if use_cache
            else None
        )
        return x, present_cache, cross_weights