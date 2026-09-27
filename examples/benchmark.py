"""
Benchmark script for TieredKVCompressor compression performance.

Reports:
- Theoretical packed-memory estimates
- Synthetic CPU tensor quantization and dequantization timings
- Tensor reconstruction errors
"""

import torch
import time
import numpy as np
from tkvc import TieredKVCompressor, AdaptiveQuantizer, Dequantizer
from tkvc.utils import (
    estimate_kv_cache_memory,
    estimate_compressed_memory,
    print_memory_comparison,
)


def run_benchmark():
    """Run the inherited synthetic tensor benchmark."""
    
    print("=" * 70)
    print("TieredKVCompressor Benchmark Suite")
    print("=" * 70)
    
    # Configuration
    configs = [
        # (model_name, hidden_size, layers, heads, max_seq)
        ("Llama-3-8B", 4096, 32, 32, 8192),
        ("Llama-3-70B", 8192, 80, 64, 8192),
        ("Mistral-7B", 4096, 32, 32, 32768),
        ("Phi-3-mini", 3072, 32, 32, 4096),
    ]
    
    bit_configs = [
        # (recent, mid, old, target_ratio)
        (4, 3, 2, "High compression"),
        (4, 4, 3, "Balanced"),
        (8, 4, 4, "High accuracy"),
    ]
    
    print("\n📊 Model Configurations:")
    print("-" * 70)
    
    results = []
    
    for model_name, hidden_size, layers, heads, max_seq in configs:
        # Estimate original memory
        original_mem = estimate_kv_cache_memory(
            hidden_size, layers, heads, max_seq, batch_size=1, dtype_bytes=2
        )
        
        # Estimate compressed memory
        compressed_mem = estimate_compressed_memory(
            hidden_size, layers, heads, max_seq, batch_size=1, target_bits=4
        )
        
        print(f"\n{model_name}:")
        print(f"  Hidden size: {hidden_size}")
        print(f"  Layers: {layers}")
        print(f"  Attention heads: {heads}")
        print(f"  Max sequence: {max_seq}")
        print(f"  Original KV memory: {original_mem:.2f} GB")
        print(f"  Compressed KV memory (4-bit): {compressed_mem:.2f} GB")
        print(f"  Theoretical ratio: {original_mem / compressed_mem:.1f}x")
        
        results.append({
            'model': model_name,
            'original_gb': original_mem,
            'compressed_gb': compressed_mem,
            'ratio': original_mem / compressed_mem,
        })
    
    # Latency benchmark
    print("\n" + "=" * 70)
    print("⏱️  Latency Benchmark")
    print("-" * 70)
    
    quantizer = AdaptiveQuantizer()
    dequantizer = Dequantizer()
    
    # Test different sizes
    sizes = [
        (1, 32, 512, 128),
        (1, 32, 2048, 128),
        (1, 32, 4096, 128),
    ]
    
    for shape in sizes:
        tensor = torch.randn(*shape, dtype=torch.float16)
        
        # Warmup
        for _ in range(10):
            q, m = quantizer._quantize_uniform(tensor, bits=4)
            _ = dequantizer.dequantize_adaptive(q, m)
        
        # Benchmark quantization
        times_q = []
        for _ in range(100):
            start = time.perf_counter()
            q, m = quantizer._quantize_uniform(tensor, bits=4)
            times_q.append((time.perf_counter() - start) * 1000)
        
        # Benchmark dequantization
        times_dq = []
        for _ in range(100):
            start = time.perf_counter()
            _ = dequantizer.dequantize_adaptive(q, m)
            times_dq.append((time.perf_counter() - start) * 1000)
        
        print(f"\nShape {shape}:")
        print(f"  Quantization: {np.mean(times_q):.3f} ms (±{np.std(times_q):.3f})")
        print(f"  Dequantization: {np.mean(times_dq):.3f} ms (±{np.std(times_dq):.3f})")
        print(f"  Total overhead: {np.mean(times_q) + np.mean(times_dq):.3f} ms")
    
    # Accuracy test
    print("\n" + "=" * 70)
    print("🎯 Tensor Reconstruction Error")
    print("-" * 70)
    
    tensor = torch.randn(1, 32, 4096, 128, dtype=torch.float16)
    
    for bits in [2, 3, 4, 8]:
        quantized, meta = quantizer._quantize_uniform(tensor, bits=bits)
        dequantized = dequantizer.dequantize_adaptive(quantized, meta)
        
        mse = (tensor - dequantized).pow(2).mean().item()
        mae = (tensor - dequantized).abs().mean().item()
        relative_error = mae / tensor.abs().mean().item()
        
        print(f"\n{bits}-bit quantization:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  Relative error: {relative_error * 100:.2f}%")
    
    # Summary
    print("\n" + "=" * 70)
    print("📋 Summary")
    print("-" * 70)
    
    print("\nTheoretical memory estimates by model configuration:")
    for r in results:
        print(f"  {r['model']}: {r['original_gb']:.1f}GB → {r['compressed_gb']:.1f}GB ({r['ratio']:.1f}x)")
    
    print("\n✅ Benchmark complete!")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
