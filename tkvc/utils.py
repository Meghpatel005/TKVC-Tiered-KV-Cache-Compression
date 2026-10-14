"""
Utility functions for memory profiling and benchmarking.
"""

import torch
import gc
from typing import Dict, Any, Optional, Tuple
import time


def get_memory_usage() -> Dict[str, float]:
    """
    Get current memory usage in GB.
    
    Returns:
        Dictionary with memory stats
    """
    result = {
        'cpu_allocated_gb': 0.0,
        'gpu_allocated_gb': 0.0,
        'gpu_reserved_gb': 0.0,
    }
    
    # CPU memory (approximate)
    import psutil
    process = psutil.Process()
    result['cpu_allocated_gb'] = process.memory_info().rss / 1024**3
    
    # GPU memory
    if torch.cuda.is_available():
        result['gpu_allocated_gb'] = torch.cuda.memory_allocated() / 1024**3
        result['gpu_reserved_gb'] = torch.cuda.memory_reserved() / 1024**3
    
    return result


def estimate_kv_cache_memory(
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    seq_length: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,  # fp16
) -> float:
    """
    Estimate KV cache memory for a model configuration.
    
    Args:
        hidden_size: Model hidden dimension
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        seq_length: Sequence length
        batch_size: Batch size
        dtype_bytes: Bytes per element (2 for fp16, 4 for fp32)
        
    Returns:
        Estimated memory in GB
    """
    head_dim = hidden_size // num_heads
    
    # KV cache: 2 (K and V) * num_layers * batch * num_heads * seq_len * head_dim
    num_elements = 2 * num_layers * batch_size * num_heads * seq_length * head_dim
    bytes_total = num_elements * dtype_bytes
    
    return bytes_total / 1024**3


def estimate_compressed_memory(
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    seq_length: int,
    batch_size: int = 1,
    target_bits: int = 4,
) -> float:
    """
    Estimate compressed KV cache memory.
    
    Args:
        target_bits: Target bits per element (2, 3, 4, or 8)
        
    Returns:
        Estimated compressed memory in GB
    """
    head_dim = hidden_size // num_heads
    
    num_elements = 2 * num_layers * batch_size * num_heads * seq_length * head_dim
    bytes_total = num_elements * target_bits // 8
    
    return bytes_total / 1024**3


def benchmark_inference(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 50,
    num_runs: int = 3,
    warmup: int = 1,
) -> Dict[str, Any]:
    """
    Benchmark model inference.
    
    Args:
        model: Model to benchmark
        input_ids: Input token IDs
        max_new_tokens: Tokens to generate
        num_runs: Number of benchmark runs
        warmup: Warmup iterations
        
    Returns:
        Dictionary with benchmark results
    """
    model.eval()
    
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            _ = model.generate(input_ids, max_new_tokens=max_new_tokens)
    
    # Benchmark
    times = []
    memory_before = []
    memory_after = []
    
    for _ in range(num_runs):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        mem_before = get_memory_usage()
        memory_before.append(mem_before)
        
        start = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(input_ids, max_new_tokens=max_new_tokens)
        end = time.perf_counter()
        
        mem_after = get_memory_usage()
        memory_after.append(mem_after)
        
        times.append(end - start)
    
    import numpy as np
    
    return {
        'mean_time_s': np.mean(times),
        'std_time_s': np.std(times),
        'tokens_per_second': max_new_tokens / np.mean(times),
        'memory_before_gb': np.mean([m['gpu_allocated_gb'] for m in memory_before]),
        'memory_after_gb': np.mean([m['gpu_allocated_gb'] for m in memory_after]),
        'memory_increase_gb': np.mean([
            after['gpu_allocated_gb'] - before['gpu_allocated_gb']
            for before, after in zip(memory_before, memory_after)
        ]),
    }


def measure_perplexity(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> float:
    """
    Measure model perplexity on input.
    
    Args:
        model: Language model
        input_ids: Input token IDs
        
    Returns:
        Perplexity value
    """
    model.eval()
    
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    
    perplexity = torch.exp(loss).item()
    return perplexity


def print_memory_comparison(
    original_gb: float,
    compressed_gb: float,
) -> str:
    """
    Print formatted memory comparison.
    
    Returns:
        Formatted string
    """
    reduction = original_gb - compressed_gb
    ratio = original_gb / compressed_gb if compressed_gb > 0 else float('inf')
    
    return f"""
╔══════════════════════════════════════════╗
║       KV Cache Memory Comparison          ║
╠══════════════════════════════════════════╣
║ Original:     {original_gb:>8.2f} GB                 ║
║ Compressed:   {compressed_gb:>8.2f} GB                 ║
║ Saved:        {reduction:>8.2f} GB                 ║
║ Ratio:        {ratio:>8.1f}x compression        ║
╚══════════════════════════════════════════╝
""".strip()


def account_tensor_bytes(original, quantized, metadata, bits_per_element):
    """Account for one tensor (or a tuple of tensors sharing metadata) on CPU.

    Original bytes are numel * element_size. Logical bytes assume dense bit
    packing, including padding elements present in quantized, plus metadata.
    Actual bytes count unique backing storages and Python tensor wrappers.
    Metadata counts unique tensor storages, wrappers, containers, and scalar
    objects using sys.getsizeof. Shared references/storage are counted once.
    This is an attributed object footprint, not RSS: allocator bookkeeping,
    fragmentation, transient work buffers and opaque C++ headers are excluded.
    Compression ratios are original/representation (higher is smaller);
    byte ratios are representation/original (lower is smaller).
    """
    import math
    import sys
    from dataclasses import is_dataclass

    originals = (original,) if isinstance(original, torch.Tensor) else tuple(original)
    tensors = (quantized,) if isinstance(quantized, torch.Tensor) else tuple(quantized)
    bits = (bits_per_element,) * len(tensors) if isinstance(bits_per_element, int) else tuple(bits_per_element)
    if not originals or len(originals) != len(tensors) or len(bits) != len(tensors):
        raise ValueError("Originals, quantized tensors and bit widths must match")
    if any(t.device.type != "cpu" for t in (*originals, *tensors)):
        raise ValueError("Byte accounting supports CPU tensors only")
    if any(not isinstance(b, int) or b <= 0 or b > 64 for b in bits):
        raise ValueError("Bit widths must be integers in [1, 64]")
    if any(t.numel() == 0 for t in originals):
        raise ValueError("Cannot account for an empty original tensor")

    seen_objects, seen_storages = set(), set()

    def footprint(obj):
        if obj is None or id(obj) in seen_objects:
            return 0
        seen_objects.add(id(obj))
        size = sys.getsizeof(obj)
        if isinstance(obj, torch.Tensor):
            if obj.device.type != "cpu":
                raise ValueError("Metadata tensors must be on CPU")
            storage = obj.untyped_storage()
            identity = (storage.data_ptr(), storage.nbytes())
            if identity not in seen_storages:
                seen_storages.add(identity)
                size += storage.nbytes()
        elif isinstance(obj, dict):
            size += sum(footprint(k) + footprint(v) for k, v in obj.items())
        elif isinstance(obj, (tuple, list)):
            size += sum(footprint(v) for v in obj)
        elif is_dataclass(obj) and not isinstance(obj, type):
            size += footprint(vars(obj))
        elif not isinstance(obj, (str, bytes, bool, int, float, torch.dtype)):
            raise TypeError(f"Unsupported metadata type: {type(obj).__name__}")
        return size

    # Metadata first, so all metadata cost is visible even if storages alias.
    metadata_bytes = footprint(metadata)
    actual = metadata_bytes + sum(footprint(t) for t in tensors)
    original_bytes = sum(t.numel() * t.element_size() for t in originals)
    logical_payload = sum((t.numel() * b + 7) // 8 for t, b in zip(tensors, bits))
    logical = logical_payload + metadata_bytes
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError("Invalid storage size")
    return {
        "original_bytes": original_bytes,
        "logical_packed_bytes": logical,
        "actual_stored_bytes": actual,
        "metadata_bytes": metadata_bytes,
        "logical_payload_bytes": logical_payload,
        "original_ratio": 1.0,
        "logical_compression_ratio": original_bytes / logical,
        "actual_compression_ratio": original_bytes / actual,
        "original_byte_ratio": 1.0,
        "logical_byte_ratio": logical / original_bytes,
        "actual_byte_ratio": actual / original_bytes,
    }
