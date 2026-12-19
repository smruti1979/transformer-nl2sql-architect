import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.attention import KVCache
from src.model.layers import (
    DecoderLayer,
    DecoderLayerCache,
    EncoderLayer,
    SinusoidalPositionalEncoding,
)


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 512
    norm_first: bool = True  # True = Pre-LN (modern), False = Post-LN (2017 paper)
    tie_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2


class Seq2SeqTransformer(nn.Module):
    """Full Encoder-Decoder Transformer engineered for low-latency autoregressive inference."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_scale = math.sqrt(config.d_model)

        # Shared token embedding table (Section 3.4 of Vaswani et al.)
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_token_id
        )
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=config.d_model, max_len=config.max_seq_len, dropout=config.dropout
        )

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    norm_first=config.norm_first,
                )
                for _ in range(config.num_encoder_layers)
            ]
        )
        self.encoder_final_norm = (
            nn.LayerNorm(config.d_model) if config.norm_first else nn.Identity()
        )

        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    norm_first=config.norm_first,
                )
                for _ in range(config.num_decoder_layers)
            ]
        )
        self.decoder_final_norm = (
            nn.LayerNorm(config.d_model) if config.norm_first else nn.Identity()
        )

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encodes source sequence once: [B, T_src] -> [B, T_src, D]."""
        if src_key_padding_mask is None:
            src_key_padding_mask = src_ids == self.config.pad_token_id

        x = self.token_embedding(src_ids) * self.embed_scale
        x = self.pos_encoding(x, offset=0)

        for layer in self.encoder_layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)

        return self.encoder_final_norm(x)

    def decode(
        self,
        tgt_ids: torch.Tensor,
        encoder_out: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        past_caches: Optional[List[DecoderLayerCache]] = None,
        use_cache: bool = False,
        return_cross_weights: bool = False,
    ) -> Tuple[
        torch.Tensor,
        Optional[List[DecoderLayerCache]],
        Optional[List[torch.Tensor]],
    ]:
        """Runs decoder forward pass (supports both full sequence and cached 1-token step)."""
        # Determine current sequence offset from cached self-attention length
        offset = 0
        if past_caches is not None and past_caches[0].self_attn is not None:
            offset = past_caches[0].self_attn.seq_len

        x = self.token_embedding(tgt_ids) * self.embed_scale
        x = self.pos_encoding(x, offset=offset)

        present_caches: List[DecoderLayerCache] = []
        all_cross_weights: List[torch.Tensor] = []

        for idx, layer in enumerate(self.decoder_layers):
            layer_past = past_caches[idx] if past_caches is not None else None
            x, layer_present, cross_w = layer(
                x=x,
                encoder_out=encoder_out,
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                past_cache=layer_past,
                use_cache=use_cache,
                return_cross_weights=return_cross_weights,
            )
            if use_cache and layer_present is not None:
                present_caches.append(layer_present)
            if return_cross_weights and cross_w is not None:
                all_cross_weights.append(cross_w)

        x = self.decoder_final_norm(x)
        logits = self.lm_head(x)  # [B, T_tgt, vocab_size]

        return (
            logits,
            present_caches if use_cache else None,
            all_cross_weights if return_cross_weights else None,
        )

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Standard teacher-forced training forward pass."""
        src_pad_mask = src_ids == self.config.pad_token_id
        tgt_pad_mask = tgt_ids == self.config.pad_token_id

        encoder_out = self.encode(src_ids, src_key_padding_mask=src_pad_mask)
        logits, _, _ = self.decode(
            tgt_ids=tgt_ids,
            encoder_out=encoder_out,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            use_cache=False,
        )
        return logits

    @torch.inference_mode()
    def generate_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 128,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive greedy decoding with toggleable KV-Cache (for latency benchmarking)."""
        self.eval()
        batch_size = src_ids.size(0)
        device = src_ids.device

        src_pad_mask = src_ids == self.config.pad_token_id
        encoder_out = self.encode(src_ids, src_key_padding_mask=src_pad_mask)

        generated = torch.full(
            (batch_size, 1),
            self.config.bos_token_id,
            dtype=torch.long,
            device=device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        past_caches: Optional[List[DecoderLayerCache]] = None

        for step in range(max_new_tokens):
            # With KV-cache, pass only the newest token (after step 0); without cache, pass full sequence
            decoder_input = generated[:, -1:] if (use_cache and step > 0) else generated

            # Cross-attention K/V only needs encoder_out on step 0 when caching
            enc_in = None if (use_cache and step > 0) else encoder_out

            logits, past_caches, _ = self.decode(
                tgt_ids=decoder_input,
                encoder_out=enc_in,
                src_key_padding_mask=src_pad_mask,
                past_caches=past_caches if use_cache else None,
                use_cache=use_cache,
            )

            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, self.config.pad_token_id),
                next_token,
            )
            generated = torch.cat([generated, next_token], dim=1)

            finished |= next_token.squeeze(1) == self.config.eos_token_id
            if finished.all():
                break

        return generated

    @staticmethod
    def _reorder_cache(
        caches: List[DecoderLayerCache], beam_idx: torch.Tensor
    ) -> List[DecoderLayerCache]:
        """Reorders self-attention KV cache along batch/beam dimension when beams branch."""
        reordered: List[DecoderLayerCache] = []
        for layer_cache in caches:
            new_self = None
            if layer_cache.self_attn is not None:
                new_self = KVCache(
                    key=layer_cache.self_attn.key.index_select(0, beam_idx),
                    value=layer_cache.self_attn.value.index_select(0, beam_idx),
                )
            # Cross-attention K/V is identical across all beams for the same source prompt
            reordered.append(
                DecoderLayerCache(
                    self_attn=new_self,
                    cross_attn=layer_cache.cross_attn,
                )
            )
        return reordered

    @torch.inference_mode()
    def generate_beam_search(
        self,
        src_ids: torch.Tensor,
        beam_size: int = 4,
        max_new_tokens: int = 128,
        length_penalty: float = 0.6,
    ) -> torch.Tensor:
        """Beam search decoding with KV-Cache reordering and Wu et al. length normalization."""
        self.eval()
        batch_size = src_ids.size(0)
        device = src_ids.device
        vocab_size = self.config.vocab_size

        src_pad_mask = src_ids == self.config.pad_token_id
        encoder_out = self.encode(src_ids, src_key_padding_mask=src_pad_mask)

        # Expand encoder outputs across beams: [B * beam_size, T_src, D]
        encoder_out = encoder_out.repeat_interleave(beam_size, dim=0)
        src_pad_mask = src_pad_mask.repeat_interleave(beam_size, dim=0)

        total_beams = batch_size * beam_size
        generated = torch.full(
            (total_beams, 1),
            self.config.bos_token_id,
            dtype=torch.long,
            device=device,
        )

        # Initialize beam scores so only beam 0 per batch item is active at step 0
        beam_scores = torch.full((batch_size, beam_size), float("-inf"), device=device)
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.view(-1)  # [B * beam_size]

        finished = torch.zeros(total_beams, dtype=torch.bool, device=device)
        past_caches: Optional[List[DecoderLayerCache]] = None

        for step in range(max_new_tokens):
            decoder_input = generated[:, -1:]
            enc_in = encoder_out if step == 0 else None

            logits, past_caches, _ = self.decode(
                tgt_ids=decoder_input,
                encoder_out=enc_in,
                src_key_padding_mask=src_pad_mask,
                past_caches=past_caches,
                use_cache=True,
            )

            log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # [B * beam_size, V]

            # Prevent finished beams from expanding into new tokens
            if finished.any():
                log_probs[finished] = float("-inf")
                log_probs[finished, self.config.pad_token_id] = 0.0

            next_scores = beam_scores.unsqueeze(1) + log_probs  # [B * beam_size, V]

            # Length normalization (Section 7 of GNMT / Vaswani et al.)
            norm_factor = ((5.0 + step + 1) / 6.0) ** length_penalty
            normalized_scores = next_scores / norm_factor

            # Select top `beam_size` candidates per batch item
            normalized_scores = normalized_scores.view(batch_size, beam_size * vocab_size)
            _, top_indices = torch.topk(normalized_scores, k=beam_size, dim=-1)

            beam_offset = top_indices // vocab_size  # Which previous beam [0..beam_size-1]
            next_tokens = top_indices % vocab_size   # Which token ID [0..V-1]

            batch_offsets = (
                torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
            )
            global_beam_idx = (batch_offsets + beam_offset).view(-1)

            # Gather unnormalized cumulative log-probs for selected beams
            beam_scores = (
                next_scores.view(batch_size, beam_size * vocab_size)
                .gather(1, top_indices)
                .view(-1)
            )

            # Reorder sequence history, finished flags, and KV caches
            generated = torch.cat(
                [generated[global_beam_idx], next_tokens.view(-1, 1)], dim=1
            )
            finished = finished[global_beam_idx] | (
                next_tokens.view(-1) == self.config.eos_token_id
            )
            if past_caches is not None:
                past_caches = self._reorder_cache(past_caches, global_beam_idx)

            if finished.all():
                break

        # Return highest-scoring beam (index 0 per batch item)
        best_sequences = generated.view(batch_size, beam_size, -1)[:, 0, :]
        return best_sequences
