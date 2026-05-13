"""
Adaptive quantization for KV cache compression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch


@dataclass
class QuantizationMeta:
    scale: torch.Tensor
    zero_point: torch.Tensor
    bits: int
    original_shape: Tuple[int, ...]
    original_dtype: torch.dtype
    original_numel: int
    pad_len: int = 0
    packed_bytes: int = 0
    renormalize_last_dim: bool = False


class AdaptiveQuantizer:
    def __init__(
        self,
        recent_bits: int = 4,
        mid_bits: int = 3,
        old_bits: int = 2,
        windows: Tuple[int, int, int] = (256, 1024, 4096),
    ):
        self.recent_bits = recent_bits
        self.mid_bits = mid_bits
        self.old_bits = old_bits
        self.windows = windows
        self.bit_to_maxval = {2: 3, 3: 7, 4: 15, 8: 255}

    def allocate_bits(self, seq_len: int) -> torch.Tensor:
        bit_allocation = torch.full((seq_len,), self.old_bits, dtype=torch.int8)
        recent_end, mid_end, _ = self.windows
        recent_actual = min(recent_end, seq_len)
        bit_allocation[seq_len - recent_actual :] = self.recent_bits
        if seq_len > recent_end:
            mid_start = max(0, seq_len - mid_end)
            mid_stop = seq_len - recent_actual
            if mid_start < mid_stop:
                bit_allocation[mid_start:mid_stop] = self.mid_bits
        return bit_allocation

    def quantize_adaptive(
        self,
        tensor: torch.Tensor,
        bit_allocation: torch.Tensor,
    ) -> Tuple[torch.Tensor, QuantizationMeta]:
        avg_bits = int(round(bit_allocation.float().mean().item()))
        target_bits = max(2, min(8, avg_bits))
        return self._quantize_uniform(tensor, target_bits)

    def _quantize_uniform(
        self,
        tensor: torch.Tensor,
        bits: int,
    ) -> Tuple[torch.Tensor, QuantizationMeta]:
        if tensor.numel() == 0:
            raise ValueError("Cannot quantize an empty tensor")

        if bits not in self.bit_to_maxval:
            bits = 8

        work = tensor.to(torch.float32)
        original_shape = tuple(work.shape)
        original_dtype = tensor.dtype
        max_int = self.bit_to_maxval[bits]

        if work.ndim >= 2:
            min_val = work.amin(dim=-1, keepdim=True)
            max_val = work.amax(dim=-1, keepdim=True)
        else:
            min_val = work.min()
            max_val = work.max()

        scale = (max_val - min_val) / max_int
        safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        quantized = ((work - min_val) / safe_scale).round().clamp(0, max_int).to(torch.uint8)

        renormalize_last_dim = False
        if work.ndim >= 2 and torch.all(work >= 0):
            row_sums = work.sum(dim=-1)
            if torch.isfinite(row_sums).all() and torch.isclose(row_sums.mean(), torch.tensor(1.0, device=work.device), atol=0.25):
                renormalize_last_dim = True

        meta = QuantizationMeta(
            scale=safe_scale.clone() if isinstance(safe_scale, torch.Tensor) else torch.tensor(safe_scale),
            zero_point=min_val.clone() if isinstance(min_val, torch.Tensor) else torch.tensor(min_val),
            bits=bits,
            original_shape=original_shape,
            original_dtype=original_dtype,
            original_numel=work.numel(),
            packed_bytes=(work.numel() * bits + 7) // 8,
            renormalize_last_dim=renormalize_last_dim,
        )
        return quantized, meta

    def quantize_blockwise(
        self,
        tensor: torch.Tensor,
        block_size: int = 128,
        bits: int = 4,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        work = tensor.to(torch.float32).flatten()
        original_shape = tuple(tensor.shape)
        pad_len = (block_size - work.numel() % block_size) % block_size
        if pad_len:
            work = torch.nn.functional.pad(work, (0, pad_len))
        blocks = work.reshape(-1, block_size)

        max_int = self.bit_to_maxval.get(bits, 15)
        block_mins = blocks.min(dim=1).values
        block_maxs = blocks.max(dim=1).values
        block_scales = (block_maxs - block_mins) / max_int
        block_scales = torch.where(block_scales == 0, torch.ones_like(block_scales), block_scales)

        quantized_blocks = ((blocks - block_mins.unsqueeze(1)) / block_scales.unsqueeze(1)).round().clamp(0, max_int).to(torch.uint8)

        meta = {
            "block_scales": block_scales,
            "block_mins": block_mins,
            "bits": bits,
            "block_size": block_size,
            "original_shape": original_shape,
            "pad_len": pad_len,
            "original_numel": tensor.numel(),
            "packed_bytes": (tensor.numel() * bits + 7) // 8,
        }
        return quantized_blocks.flatten(), meta
