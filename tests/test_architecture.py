import torch
from src.model.transformer import Seq2SeqTransformer, TransformerConfig


def test_causal_mask_zero_future_leakage():
    """Verifies that modifying future target tokens produces ZERO gradient on earlier positions."""
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=100, d_model=32, n_heads=4, num_encoder_layers=2, num_decoder_layers=2, dropout=0.0)
    model = Seq2SeqTransformer(cfg).eval()

    src = torch.randint(4, 99, (2, 10))
    tgt = torch.randint(4, 99, (2, 8))

    logits_1 = model(src, tgt)

    # Perturb token at index 5 and verify logits at indices 0..4 are strictly identical
    tgt_modified = tgt.clone()
    tgt_modified[:, 5] = (tgt_modified[:, 5] + 1) % 90 + 4
    logits_2 = model(src, tgt_modified)

    assert torch.allclose(logits_1[:, :5, :], logits_2[:, :5, :], atol=1e-6), (
        "Causal mask leakage detected: future token affected past predictions!"
    )


def test_greedy_kv_cache_exact_parity():
    """Verifies greedy generation with KV-Cache produces identical token IDs to uncached generation."""
    torch.manual_seed(42)
    cfg = TransformerConfig(vocab_size=120, d_model=64, n_heads=4, dropout=0.0)
    model = Seq2SeqTransformer(cfg).eval()

    src = torch.randint(5, 115, (3, 12))
    out_uncached = model.generate_greedy(src, max_new_tokens=16, use_cache=False)
    out_cached = model.generate_greedy(src, max_new_tokens=16, use_cache=True)

    assert torch.equal(out_uncached, out_cached), "KV-Cache decoding diverged from uncached decoding!"