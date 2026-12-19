import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KVCache:
    """Stores cached Key and Value tensors for a single attention layer.
    
    Shapes:
        key:   [batch_size, n_heads, cached_seq_len, d_head]
        value: [batch_size, n_heads, cached_seq_len, d_head]
    """
    key: torch.Tensor
    value: torch.Tensor

    @property
    def seq_len(self) -> int:
        return self.key.size(2)


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention with optional autoregressive KV-Caching.
    
    Supports:
      1. Training / Prefill pass (use_cache=False or past_kv=None)
      2. Incremental autoregressive decoding (past_kv provided)
      3. Both Self-Attention and Encoder-Decoder Cross-Attention
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        is_causal: bool = False,
        is_cross_attention: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.is_causal = is_causal
        self.is_cross_attention = is_cross_attention

        # Linear projections (bias=False is standard in modern Transformer variants)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape [B, T, D] -> [B, H, T, d_head]."""
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape [B, H, T, d_head] -> [B, T, D]."""
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def _build_causal_mask(
        self,
        q_len: int,
        k_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Builds an upper-triangular causal mask accounting for cached prefix length.
        
        When q_len == 1 (incremental decoding) and k_len == past_len + 1,
        the single new query token can attend to all k_len tokens (no masking needed).
        When q_len > 1 (prefill with existing cache), query at index i corresponds
        to absolute position (past_len + i) and can attend up to key index (past_len + i).
        """
        past_len = k_len - q_len
        # Row indices: [0 .. q_len - 1], Col indices: [0 .. k_len - 1]
        q_idx = torch.arange(q_len, device=device).unsqueeze(1) + past_len
        k_idx = torch.arange(k_len, device=device).unsqueeze(0)
        # True where masked out (future positions)
        causal_mask = k_idx > q_idx
        return causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, q_len, k_len]

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache], Optional[torch.Tensor]]:
        """
        Args:
            query: [B, T_q, D]
            key:   [B, T_k, D] (optional if self-attention or cross-attention with past_kv)
            value: [B, T_k, D] (optional if self-attention or cross-attention with past_kv)
            key_padding_mask: Boolean mask [B, T_k] where True indicates PAD tokens to ignore.
            past_kv: Optional KVCache from previous decoding steps.
            use_cache: If True, returns updated KVCache for next decoding step.
            return_weights: If True, returns attention probabilities [B, H, T_q, T_k] for visualization.

        Returns:
            output: [B, T_q, D]
            present_kv: Updated KVCache if use_cache=True else None
            attn_weights: Attention probabilities if return_weights=True else None
        """
        q = self._split_heads(self.w_q(query))  # [B, H, T_q, d_head]

        # 1. Compute or retrieve Keys & Values
        if self.is_cross_attention and past_kv is not None:
            # In cross-attention, encoder K & V are static across all decoding steps
            k, v = past_kv.key, past_kv.value
        else:
            k_in = query if key is None else key
            v_in = query if value is None else value

            k = self._split_heads(self.w_k(k_in))  # [B, H, T_k, d_head]
            v = self._split_heads(self.w_v(v_in))  # [B, H, T_k, d_head]

            # Append new K, V to cache along sequence dimension (dim=2) for self-attention
            if past_kv is not None and not self.is_cross_attention:
                k = torch.cat([past_kv.key, k], dim=2)
                v = torch.cat([past_kv.value, v], dim=2)

        present_kv = KVCache(key=k, value=v) if use_cache else None

        # 2. Scaled Dot-Product Attention: [B, H, T_q, d_head] @ [B, H, d_head, T_k]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T_q, T_k]

        # 3. Apply Causal Mask (if decoder self-attention)
        if self.is_causal:
            q_len, k_len = q.size(2), k.size(2)
            if q_len > 1:  # Only needed during training or multi-token prompt prefill
                causal_mask = self._build_causal_mask(q_len, k_len, query.device)
                attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

        # 4. Apply Padding Mask (e.g., ignoring encoder <PAD> tokens in cross-attention)
        if key_padding_mask is not None:
            # Expand [B, T_k] -> [B, 1, 1, T_k]
            pad_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(pad_mask, float("-inf"))

        # 5. Softmax & Dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs_dropped = self.attn_dropout(attn_probs)

        # 6. Weighted sum of Values & Output Projection
        context = torch.matmul(attn_probs_dropped, v)  # [B, H, T_q, d_head]
        output = self.w_o(self._merge_heads(context))  # [B, T_q, D]

        weights_out = attn_probs if return_weights else None
        return output, present_kv, weights_out