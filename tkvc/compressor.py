"""
TieredKVCompressor - Main compression engine.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .dequantize import Dequantizer
from .quantize import AdaptiveQuantizer
from .utils import account_tensor_bytes


@dataclass
class CompressionStats:
    original_bytes: int = 0
    compressed_bytes: int = 0
    compression_ratio: float = 1.0
    avg_latency_ms: float = 0.0
    tokens_processed: int = 0
    logical_packed_bytes: int = 0
    actual_stored_bytes: int = 0
    metadata_bytes: int = 0
    logical_compression_ratio: float = 1.0
    actual_compression_ratio: float = 1.0


@dataclass
class CompressedKVLayer:
    key: torch.Tensor
    value: torch.Tensor
    key_meta: Any
    value_meta: Any


class TieredKVCompressor:
    def __init__(
        self,
        model: nn.Module,
        target_memory_gb: Optional[float] = None,
        compression_ratio: float = 4.0,
        recent_token_bits: int = 4,
        mid_token_bits: int = 3,
        old_token_bits: int = 2,
        window_sizes: Tuple[int, int, int] = (256, 1024, 4096),
        enable_profiling: bool = True,
    ):
        self.model = model
        self.compression_ratio = compression_ratio
        self.recent_token_bits = recent_token_bits
        self.mid_token_bits = mid_token_bits
        self.old_token_bits = old_token_bits
        self.window_sizes = window_sizes
        self.enable_profiling = enable_profiling

        self.quantizer = AdaptiveQuantizer(
            recent_bits=recent_token_bits,
            mid_bits=mid_token_bits,
            old_bits=old_token_bits,
            windows=window_sizes,
        )
        self.dequantizer = Dequantizer()
        self.stats = CompressionStats()
        self._hooks_registered = False
        self._original_forward = None
        self._compressed_kv_cache: Dict[int, torch.Tensor] = {}

        if target_memory_gb is not None:
            estimated_original = self._estimate_kv_memory()
            target_bytes = target_memory_gb * 1024**3
            self.compression_ratio = max(1.0, estimated_original / target_bytes)

    def _estimate_kv_memory(self) -> float:
        config = getattr(self.model, "config", None)
        if config is None:
            return 4 * 1024**3
        hidden_size = getattr(config, "hidden_size", 4096)
        num_layers = getattr(config, "num_hidden_layers", 32)
        num_heads = getattr(config, "num_attention_heads", 32)
        max_position = getattr(config, "max_position_embeddings", 8192)
        head_dim = hidden_size // num_heads
        bytes_per_token = 2 * num_layers * num_heads * head_dim * 2
        return bytes_per_token * max_position

    def compress_kv_cache(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        import time

        start_time = time.perf_counter()
        seq_len = key_states.shape[2]
        bit_allocation = self.quantizer.allocate_bits(seq_len)
        compressed_keys, key_meta = self.quantizer.quantize_adaptive(key_states, bit_allocation)
        compressed_values, value_meta = self.quantizer.quantize_adaptive(value_states, bit_allocation)

        metadata = {
            "layer_idx": layer_idx,
            "bit_allocation": bit_allocation,
            "key_meta": key_meta,
            "value_meta": value_meta,
            "original_shape": key_states.shape,
        }

        if self.enable_profiling:
            elapsed = (time.perf_counter() - start_time) * 1000
            self.stats.avg_latency_ms = (
                (self.stats.avg_latency_ms * self.stats.tokens_processed + elapsed)
                / (self.stats.tokens_processed + seq_len)
            )
            self.stats.tokens_processed += seq_len
            original_bytes = key_states.numel() * key_states.element_size() + value_states.numel() * value_states.element_size()
            compressed_bytes = int(getattr(key_meta, "packed_bytes", compressed_keys.numel())) + int(getattr(value_meta, "packed_bytes", compressed_values.numel()))
            self.stats.original_bytes += original_bytes
            self.stats.compressed_bytes += compressed_bytes
            self.stats.compression_ratio = self.stats.original_bytes / max(1, self.stats.compressed_bytes)
            accounting = account_tensor_bytes(
                (key_states, value_states), (compressed_keys, compressed_values),
                metadata, (key_meta.bits, value_meta.bits),
            )
            for name in ("logical_packed_bytes", "actual_stored_bytes", "metadata_bytes"):
                setattr(self.stats, name, getattr(self.stats, name) + accounting[name])
            self.stats.logical_compression_ratio = (
                self.stats.original_bytes / self.stats.logical_packed_bytes
            )
            self.stats.actual_compression_ratio = (
                self.stats.original_bytes / self.stats.actual_stored_bytes
            )

        return compressed_keys, compressed_values, metadata

    def compress_past_key_values(self, past_key_values: Any) -> Any:
        if past_key_values is None:
            return None

        compressed_layers = []
        for layer_idx, layer_cache in enumerate(past_key_values):
            if isinstance(layer_cache, CompressedKVLayer):
                compressed_layers.append(layer_cache)
                continue
            if not isinstance(layer_cache, (tuple, list)) or len(layer_cache) < 2:
                compressed_layers.append(layer_cache)
                continue
            key_states, value_states = layer_cache[:2]
            compressed_key, compressed_value, metadata = self.compress_kv_cache(key_states, value_states, layer_idx)
            compressed_layers.append(
                CompressedKVLayer(
                    key=compressed_key,
                    value=compressed_value,
                    key_meta=metadata["key_meta"],
                    value_meta=metadata["value_meta"],
                )
            )
        return tuple(compressed_layers)

    def decompress_past_key_values(self, past_key_values: Any) -> Any:
        if past_key_values is None:
            return None

        decompressed_layers = []
        for layer_cache in past_key_values:
            if isinstance(layer_cache, CompressedKVLayer):
                key_states = self.dequantizer.dequantize_adaptive(layer_cache.key, layer_cache.key_meta)
                value_states = self.dequantizer.dequantize_adaptive(layer_cache.value, layer_cache.value_meta)
                decompressed_layers.append((key_states, value_states))
            else:
                decompressed_layers.append(layer_cache)
        return tuple(decompressed_layers)

    def _extract_past_key_values(self, output: Any) -> tuple[Any, Any]:
        if hasattr(output, "past_key_values"):
            return getattr(output, "past_key_values"), "attr"
        if isinstance(output, (tuple, list)):
            for idx, item in enumerate(output):
                if self._looks_like_past_key_values(item):
                    return item, idx
        if isinstance(output, dict) and "past_key_values" in output:
            return output["past_key_values"], "dict"
        return None, None

    def _looks_like_past_key_values(self, candidate: Any) -> bool:
        if not isinstance(candidate, (tuple, list)) or not candidate:
            return False
        first = candidate[0]
        if isinstance(first, CompressedKVLayer):
            return True
        return isinstance(first, (tuple, list)) and len(first) >= 2 and all(isinstance(t, torch.Tensor) for t in first[:2])

    def _replace_past_key_values(self, output: Any, past_key_values: Any, location: Any) -> Any:
        if location == "attr":
            try:
                output.past_key_values = past_key_values
                return output
            except Exception:
                pass
            if hasattr(output, "to_tuple"):
                data = dict(output)
                data["past_key_values"] = past_key_values
                return output.__class__(**data)
            return output
        if location == "dict":
            new_output = dict(output)
            new_output["past_key_values"] = past_key_values
            return new_output
        if isinstance(location, int) and isinstance(output, tuple):
            mutable = list(output)
            mutable[location] = past_key_values
            return tuple(mutable)
        return output

    def _wrap_forward(self):
        def wrapped_forward(model_self, *args, **kwargs):
            past_key_values = kwargs.get("past_key_values")
            if past_key_values is not None:
                kwargs["past_key_values"] = self.decompress_past_key_values(past_key_values)

            output = self._original_forward(*args, **kwargs)
            current_pkv, location = self._extract_past_key_values(output)
            if current_pkv is None:
                return output

            compressed_pkv = self.compress_past_key_values(current_pkv)
            return self._replace_past_key_values(output, compressed_pkv, location)

        return types.MethodType(wrapped_forward, self.model)

    def decompress_kv_cache(
        self,
        compressed_keys: torch.Tensor,
        compressed_values: torch.Tensor,
        metadata: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        keys = self.dequantizer.dequantize_adaptive(compressed_keys, metadata["key_meta"])
        values = self.dequantizer.dequantize_adaptive(compressed_values, metadata["value_meta"])
        return keys, values

    def enable(self) -> None:
        if not self._hooks_registered:
            self._original_forward = self.model.forward
            self.model.forward = self._wrap_forward()
            self._hooks_registered = True

    def disable(self) -> None:
        if self._hooks_registered:
            if self._original_forward is not None:
                self.model.forward = self._original_forward
            self._hooks_registered = False

    def get_stats(self) -> CompressionStats:
        """Return cumulative run accounting, not live cache occupancy.

        compressed_bytes/compression_ratio retain the upstream payload-only
        estimate. The explicit logical/actual fields include metadata.
        """
        return self.stats

    def reset_stats(self) -> None:
        self.stats = CompressionStats()

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()
        return False


# Exists for upstream API compatibility.
KVQuant = TieredKVCompressor
