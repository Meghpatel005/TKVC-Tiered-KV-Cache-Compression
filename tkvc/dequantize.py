"""
Dequantization with SIMD optimization.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch

from .quantize import AdaptiveQuantizer


class Dequantizer:
    def __init__(self, target_dtype: torch.dtype = torch.float16):
        self.target_dtype = target_dtype

    def dequantize_adaptive(self, quantized: torch.Tensor, meta: Any) -> torch.Tensor:
        q = quantized.to(torch.float32)
        dequantized = q * meta.scale.float() + meta.zero_point.float()
        if getattr(meta, "renormalize_last_dim", False) and dequantized.ndim >= 2:
            denom = dequantized.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            dequantized = dequantized / denom
        return dequantized.to(self.target_dtype)

    def dequantize_blockwise(self, quantized: torch.Tensor, meta: Dict[str, Any]) -> torch.Tensor:
        block_size = meta["block_size"]
        original_shape = meta["original_shape"]
        pad_len = meta["pad_len"]
        original_numel = meta.get("original_numel", int(torch.tensor(original_shape).prod().item()))
        bits = meta["bits"]
        unpacked = quantized.flatten().to(torch.float32)
        blocks = unpacked.reshape(-1, block_size)
        dequantized = blocks * meta["block_scales"].unsqueeze(1).float() + meta["block_mins"].unsqueeze(1).float()
        dequantized = dequantized.flatten()
        if pad_len > 0:
            dequantized = dequantized[:-pad_len]
        return dequantized[:original_numel].reshape(original_shape).to(self.target_dtype)

    def dequantize_simd(
        self,
        quantized: np.ndarray,
        scales: np.ndarray,
        zero_points: np.ndarray,
        original_shape: Tuple[int, ...],
    ) -> np.ndarray:
        dequantized = quantized.astype(np.float32) * scales + zero_points
        return dequantized.reshape(original_shape)


def benchmark_dequantization(
    shape: Tuple[int, int, int, int] = (1, 32, 4096, 128),
    bits: int = 4,
    num_iterations: int = 100,
) -> Dict[str, float]:
    import time

    device = "cpu"
    original = torch.randn(shape, dtype=torch.float16, device=device)
    quantizer = AdaptiveQuantizer()
    dequantizer = Dequantizer()

    quantized, meta = quantizer._quantize_uniform(original, bits)
    for _ in range(10):
        _ = dequantizer.dequantize_adaptive(quantized, meta)

    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = dequantizer.dequantize_adaptive(quantized, meta)
        times.append(time.perf_counter() - start)

    return {
        "mean_ms": np.mean(times) * 1000,
        "std_ms": np.std(times) * 1000,
        "min_ms": np.min(times) * 1000,
        "max_ms": np.max(times) * 1000,
        "throughput_gb_s": (original.numel() * 2) / (np.mean(times) * 1024**3),
    }
