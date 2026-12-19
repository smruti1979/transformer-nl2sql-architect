import time
import torch
from src.model.transformer import Seq2SeqTransformer, TransformerConfig


def benchmark_kv_cache(
    batch_sizes=(1, 8, 32),
    src_len=48,
    gen_tokens=64,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TransformerConfig(vocab_size=8192, d_model=256, n_heads=8)
    model = Seq2SeqTransformer(config).to(device).eval()

    print(f"Device: {device} | Gen Tokens: {gen_tokens}")
    print("-" * 78)
    print(f"{'Batch':<8} | {'No-Cache (ms)':<15} | {'KV-Cache (ms)':<15} | {'Speedup':<10} | {'Peak VRAM (MB)':<15}")
    print("-" * 78)

    for bs in batch_sizes:
        src = torch.randint(5, 1000, (bs, src_len), device=device)

        # Warmup
        _ = model.generate_greedy(src, max_new_tokens=8, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # 1. Without KV-Cache
        t0 = time.perf_counter()
        _ = model.generate_greedy(src, max_new_tokens=gen_tokens, use_cache=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        no_cache_ms = (time.perf_counter() - t0) * 1000

        # 2. With KV-Cache
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        _ = model.generate_greedy(src, max_new_tokens=gen_tokens, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        kv_cache_ms = (time.perf_counter() - t0) * 1000

        peak_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        speedup = no_cache_ms / max(kv_cache_ms, 1e-6)
        print(
            f"{bs:<8} | {no_cache_ms:<15.2f} | {kv_cache_ms:<15.2f} | {speedup:<9.2f}x | {peak_mb:<15.1f}"
        )


if __name__ == "__main__":
    benchmark_kv_cache()