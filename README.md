# TKVC — Tiered KV Cache Compression

## Upstream

This project derives from [kvquant](https://github.com/AmSach/kvquant) (MIT, as declared in the upstream package metadata). The quantization core is upstream work; my contribution is the evaluation layer. The copied upstream revision has no LICENSE file.

RESULTS: [seeded CPU sweep](artifacts/results/summary.md), [raw JSON](artifacts/results/sweep.json), [CSV](artifacts/results/sweep.csv), and [error/storage plot](artifacts/results/pareto_error_vs_ratio.png).

## Current implementation

`tkvc` exposes the upstream tensor quantization, reconstruction, cache wrapping, and statistics helpers under a new package name. The evaluation layer records seeded synthetic CPU results in `artifacts/results/`.

- `allocate_bits()` creates a recency-based token allocation. `quantize_adaptive()` averages and rounds that allocation, then quantizes the whole tensor at one bit depth. It does not apply separate bit depths to individual token tiers.
- Quantized values are stored as `torch.uint8`, one byte per element. The compression path does not call the bit-packing helpers.
- `get_stats().compressed_bytes` and `compression_ratio` retain the upstream payload-only estimate for compatibility. New `logical_packed_bytes`, `actual_stored_bytes`, `metadata_bytes`, `logical_compression_ratio`, and `actual_compression_ratio` fields include metadata. These are cumulative per-call totals, not live cache occupancy.
- `get_stats().original_bytes` accumulates input tensor element counts multiplied by their element sizes.
- Cache wrapping handles the cache forms implemented in `tkvc/compressor.py`. The tests use mock models; they do not establish compatibility or quality for downloaded language models.

## Install

From this checkout:

```bash
pip install -e ".[dev]"
```

## Quick start

```python
import torch
from tkvc import TieredKVCompressor

model = torch.nn.Linear(64, 64)
compressor = TieredKVCompressor(model)
key = torch.randn(1, 32, 128, 64, dtype=torch.float16)
value = torch.randn_like(key)

compressed_key, compressed_value, metadata = compressor.compress_kv_cache(
    key, value, layer_idx=0
)
restored_key, restored_value = compressor.decompress_kv_cache(
    compressed_key, compressed_value, metadata
)

print(restored_key.shape)
print(compressor.get_stats())  # Separate logical and actual storage totals.
```

## API

`TieredKVCompressor` provides `compress_kv_cache()`, `decompress_kv_cache()`, `compress_past_key_values()`, `decompress_past_key_values()`, `enable()`, `disable()`, `get_stats()`, and `reset_stats()`.

`KVQuant = TieredKVCompressor` remains available from `tkvc` and `tkvc.compressor` for upstream API compatibility. Imports use the new `tkvc` package name.

```python
from tkvc import AdaptiveQuantizer, Dequantizer

quantizer = AdaptiveQuantizer(
    recent_bits=4,
    mid_bits=3,
    old_bits=2,
    windows=(256, 1024, 4096),
)
dequantizer = Dequantizer(target_dtype=torch.float16)
```

`AdaptiveQuantizer` exposes `allocate_bits()`, `quantize_adaptive()`, `_quantize_uniform()`, and `quantize_blockwise()`. `Dequantizer` exposes the corresponding adaptive and blockwise reconstruction methods, plus `dequantize_simd()` for NumPy arrays.

## Tests and benchmark

```bash
PYTHONPATH=. pytest -q
PYTHONPATH=. python examples/benchmark.py
```

The inherited benchmark uses synthetic CPU tensors without loading a model. It prints configuration-based memory estimates, uniform quantization and dequantization timings, and reconstruction errors. It does not compare a per-token tiered implementation against a uniform baseline, seed its random inputs, plot results, or write artifact files. Its model names label configurations rather than measured model runs.

The test suite covers allocation, tensor round-trips, statistics, and mock cache wrapping. These checks do not measure language-model perplexity or end-to-end generation performance.

## Seeded baseline sweep

Install the optional plotting dependency and run:

```bash
pip install -e ".[dev,bench]"
PYTHONPATH=. python examples/bench_sweep.py
```

The registry includes an fp16 clone control, signed int8 per-tensor affine, flat
4-bit per-tensor affine, upstream blockwise 4-bit (128-element blocks), and the
unchanged upstream adaptive path. The adaptive allocation is averaged and rounded;
this benchmark does not implement true per-token mixed precision. Scale granularity
differs between methods, so comparisons are between these implementations, not
an isolated experiment on tiering alone.

Defaults: `(1, 8, sequence_length, 128)` fp16 tensors; sequence lengths 512, 2048,
8192; seeds 0, 1, 2; one CPU thread; two warmups and five repetitions per seed.
Gaussian and paired Gaussian-with-outlier inputs share the same seeded base draws.
For outliers, four seeded last-dimension channels are scaled 20× before casting to
fp16. Method order is shuffled with a fixed seed. Timing is a per-seed median;
summary values are mean ± sample standard deviation across seeds, not confidence
intervals. Both encode and decode for the fp16 control perform a copy.

`tkvc.utils.account_tensor_bytes()` reports original payload bytes, ideal packed
bytes plus metadata, and actual backing storage plus Python wrappers and metadata.
It includes scales/offsets, allocation tensors, dictionaries, dataclass fields,
container and scalar sizes, and deduplicates shared references/storage within a
call. Block padding is counted in logical payload. It excludes opaque C++ headers,
allocator bookkeeping, temporary buffers, fragmentation, and process-wide RSS.
Python metadata sizes are runtime-dependent. This is retained object accounting,
not a process memory profiler. Both original/stored compression factors (higher
is better) and stored/original byte ratios (lower is better) are in JSON and CSV.

The original pre-extension benchmark stdout and environment are preserved in
`artifacts/baseline/benchmark.log` and `artifacts/baseline/env.txt`. The sweep JSON
contains its own environment and pip freeze after installing matplotlib. The
existing audit venv has an upstream editable installation; `PYTHONPATH=.` imports
this checkout's `tkvc` code for these commands.

CSV and the Markdown summary are derived from the saved JSON. Regenerate only
the plot from persisted measurements with:

```bash
PYTHONPATH=. python examples/bench_sweep.py --plot-only artifacts/results/sweep.json
```

## Source layout

- `tkvc/quantize.py`: upstream quantization core
- `tkvc/dequantize.py`: upstream reconstruction core
- `tkvc/packing.py`: packing helpers, unused by the compression path
- `tkvc/compressor.py`: cache compression and model wrapping
- `tkvc/hooks.py`: hook compatibility helpers
- `tkvc/utils.py`: memory estimation and benchmarking helpers
- `examples/`: inherited usage and synthetic benchmark scripts
- `tests/`: correctness checks

## License

Upstream package metadata declares MIT. No LICENSE file was present in the copied upstream revision.
