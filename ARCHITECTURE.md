# System Architecture & Engineering Trade-Offs

This document details the low-level architectural decisions, memory complexity trade-offs, training stability ablations, and inference optimizations implemented in this repository.

---

## 1. End-to-End Inference Dataflow & KV-Cache Topology

During autoregressive SQL generation, standard Transformer decoders recompute Key (K) and Value (V) projections for all prior tokens at every step, resulting in \(\mathcal{O}(T^2)\) projection and attention overhead.

This implementation splits caching across two distinct attention pathways inside `DecoderLayer`:

```text
                        ENCODER PASS (Executed Once at t = 0)
  [src_ids: B x T_src] ---> [Token Emb + Sinusoidal PE] ---> [4x EncoderLayer]
                                                                    |
                                                        [encoder_out: B x T_src x D]
                                                                    |
                                         +--------------------------+
                                         | (Projected once at t=0, cached by reference)
                                         v
                        DECODER STEP t (Incremental: tgt_ids = B x 1)
  [token_t] ---> [Emb + PE(offset=t)] ---> [LayerNorm (Pre-LN)]
                                                  |
                        +-------------------------+
                        v
             +---------------------+       +-----------------------------------+

             | Causal Self-Attn    | <---> | Self-Attn KVCache                 |
             | Q: [B, H, 1, d_h]   |       | Append K_t, V_t along seq dim     |
             +---------------------+       | Shape: [B, H, t+1, d_h]           |
                        |                  +-----------------------------------+
                        +---> (+) Residual
                               |
                        +------+
                        v
             +---------------------+       +-----------------------------------+

             | Cross-Attention     | <---> | Cross-Attn KVCache (Static)       |
             | Q: [B, H, 1, d_h]   |       | Reused across all steps & beams   |
             +---------------------+       | Shape: [B, H, T_src, d_h]         |
                        |                  +-----------------------------------+
                        +---> (+) Residual ---> [FFN (GELU)] ---> (+) ---> [LM Head]
```

### Key Caching Optimizations
1. **Self-Attention Incremental Growth:** Only the newly generated token (`T_q = 1`) passes through `w_q`, `w_k`, and `w_v`. New $K_t, V_t$ slices are concatenated along `dim=2`, reducing per-step self-attention complexity from $\mathcal{O}(t^2)$ to $\mathcal{O}(t)$.
2. **Static Cross-Attention Reuse:** Because `encoder_out` does not change during decoding, `w_k(encoder_out)` and `w_v(encoder_out)` are computed **only at `step == 0`** and stored in `DecoderLayerCache.cross_attn`. This eliminates $2 \times d_{\text{model}}^2$ matrix multiplications per decoder layer on every subsequent token.
3. **Zero-Copy Beam Search Reordering (`_reorder_cache`):** When beam candidates branch or swap ranks, `index_select` is applied **exclusively** to `self_attn` caches. `cross_attn` caches are passed by pointer reference across all beams for the same input query, avoiding a `beam_size` memory multiplier on encoder states.

---

## 2. KV-Cache Memory Footprint Formulation

For a model with $L$ decoder layers, $H$ heads, head dimension $d_h$ (where $d_{\text{model}} = H \cdot d_h$), batch size $B$, and precision $p$ bytes per element ($p = 2$ for FP16, $p = 4$ for FP32):

$$\text{VRAM}_{\text{KV}} = B \cdot L \cdot 2 \cdot H \cdot d_h \cdot (T_{\text{src}} + T_{\text{tgt}}) \cdot p$$

For our default configuration ($L = 4$, $d_{\text{model}} = 256$, $T_{\text{src}} = 48$, $T_{\text{tgt}} = 64$, FP16):
* **Per-Sequence KV Footprint:** $4 \times 2 \times 256 \times (48 + 64) \times 2\text{ bytes} \approx \mathbf{458.8\text{ KB}}$
* **Batch Size 32 KV Footprint:** $\approx \mathbf{14.3\text{ MB}}$

**Architectural Takeaway:** On a T4 GPU (15 GB VRAM), KV-cache memory overhead is negligible relative to model weights (~44 MB), making batch-level KV-caching strictly compute-bound rather than memory-bandwidth-bound for sequence lengths under 512 tokens.

---

## 3. Architectural Design Trade-Offs

| Decision Area | Chosen Design | Alternative Considered | Rationale & Trade-Off |
| :--- | :--- | :--- | :--- |
| **Layer Normalization** | **Pre-LN** (`norm_first=True`) as default, with Post-LN toggle | Post-LN only (Vaswani et al., 2017) | Post-LN places LayerNorm on the main residual path, causing large gradient magnitudes near output layers and requiring delicate warmup tuning. Pre-LN preserves an unimpeded identity residual highway, yielding faster convergence on T4 GPUs. |
| **Tokenization** | **Custom Byte-Level BPE** (`vocab_size=8,192`) | Pre-trained 50k+ LLM tokenizer (e.g., GPT-2/Llama) | A 50k vocabulary bloats the tied embedding/LM-head matrix ($50,000 \times 256 = 12.8\text{M}$ params—larger than the entire Transformer body). A domain-specific 8k BPE keeps embeddings compact ($2.1\text{M}$ params) while preserving SQL keywords (`SELECT`, `WHERE`, `COUNT`) as single tokens. |
| **Batching Strategy** | **Length-Bucketed Sampling** (`BucketBatchSampler`) | Uniform random batching | SQL queries vary widely in length (10 to 90 tokens). Random batching pads every sequence to the longest outlier in the batch, wasting up to 40% of attention FLOPs on `<PAD>` tokens. Mega-batch sorting cuts training wall-clock time by ~25% while maintaining stochasticity. |
| **Weight Tying** | Shared `token_embedding` & `lm_head` weights | Separate input/output matrices | Follows Section 3.4 of Vaswani et al., reducing parameter count by ~18% and improving generalization on low-frequency schema column names. |
| **Precision & Stability** | `torch.amp` (FP16) + FP32 Softmax/LayerNorm | Pure FP32 | Halves activation memory and leverages T4 Tensor Cores while keeping softmax reductions in FP32 to prevent `-inf` mask overflow. |

---

## 4. Ablation & Benchmark Results

### A. Training Stability & Convergence (Pre-LN vs. Post-LN)
*Trained for 20 epochs on WikiSQL (`56,355` train pairs, `batch_size=96`, FP16 AMP, ~27.5k tokens/sec on NVIDIA T4):*

| Variant | Warmup Steps | Best Val Loss | Val Perplexity | Exact-Match Acc (%) | Convergence Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-LN (`norm_first=True`)** | 1,500 | `1.4941` | `4.46` | `47.20%` | Smooth, monotonic convergence from Epoch 1 (`5.14` -> `1.36` train loss) with zero gradient spikes |
| **Post-LN (`norm_first=False`)** | 1,500 | *Optional* | *Optional* | *Optional* | Original 2017 Vaswani et al. placement; toggle `norm_first=False` in `TransformerConfig` to run baseline ablation |


### B. Autoregressive Decoding Latency (`benchmarks/profile_latency.py`)
*Measured on NVIDIA T4 GPU (`src_len=48`, `gen_tokens=64`, FP32 eager mode):*


| Batch Size | No-Cache (ms) | KV-Cache (ms) | Tokens/Sec (Cached) | Speedup | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | `361.85` | `288.78` | `221.6` | `1.25x` | `234.8` |
| **8** | `423.15` | `308.03` | `1,662.2` | `1.37x` | `245.3` |
| **32** | `487.50` | `347.11` | `5,899.9` | `1.40x` | `285.4` |


### C. Runtime Execution Comparison (PyTorch Eager vs. ONNX Runtime)
*Measured on CPU deployment target for single-query serving (`batch_size=1`, `src_len=48`, averaged over 100 runs):*

| Runtime Backend | Encoder Latency (ms) | Decoder Step Latency (ms) | Notes |
| :--- | :---: | :---: | :--- |
| **PyTorch Eager (CPU)** | `7.02` | `4.89` | Python dispatch overhead visible at `batch_size=1` |
| **ONNX Runtime (Opset 18)** | `4.74` | `2.16` | **1.48x** faster encoder & **2.26x** faster decoder step via graph-level operator fusion |


---

## 5. Verification & Production Guardrails

To ensure correctness before deployment, `tests/test_architecture.py` enforces two mathematical invariants in CI:
1. **Strict Causality (`test_causal_mask_zero_future_leakage`):** Perturbing token $t_k$ in the target sequence must produce a `0.0` delta (within `1e-6` floating-point tolerance) across all output logits at positions $t < k$.
2. **Cache Equivalence (`test_greedy_kv_cache_exact_parity`):** Token sequences generated via incremental `KVCache` decoding must match full-sequence uncached decoding bit-for-bit across multi-item batches.

---

## 6. Future Production Roadmap
* **Grouped-Query Attention (GQA):** Share $K, V$ heads across query head groups to compress KV-cache VRAM by 2x–4x for longer multi-table schemas (Spider dataset).
* **Rotary Position Embeddings (RoPE):** Replace additive sinusoidal embeddings with relative rotary embeddings to improve length extrapolation on complex nested SQL queries.
* **SQLite Execution-Guided Decoding:** Integrate a lightweight SQLite AST/execution validator inside beam search to prune syntactically invalid SQL candidates mid-generation.