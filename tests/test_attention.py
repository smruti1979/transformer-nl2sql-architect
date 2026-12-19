if __name__ == "__main__":
    torch.manual_seed(42)
    B, T, D, H = 2, 6, 64, 4
    mha = MultiHeadAttention(d_model=D, n_heads=H, dropout=0.0, is_causal=True)
    mha.eval()

    x = torch.randn(B, T, D)

    # 1. Full sequence pass (no cache)
    full_out, _, _ = mha(x, use_cache=False)

    # 2. Incremental token-by-token pass (with KV cache)
    cached_outs = []
    cache = None
    for t in range(T):
        step_out, cache, _ = mha(x[:, t : t + 1, :], past_kv=cache, use_cache=True)
        cached_outs.append(step_out)
    cached_out = torch.cat(cached_outs, dim=1)

    max_diff = (full_out - cached_out).abs().max().item()
    print(f"Max numerical difference: {max_diff:.2e}")
    assert torch.allclose(full_out, cached_out, atol=1e-6), "KV-Cache mismatch!"
    print("KV-Cache equivalence verified.")