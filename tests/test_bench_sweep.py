import csv
import json
import math
import sys

import pytest
import torch

from examples.bench_sweep import (
    BASELINES,
    flat_affine,
    make_tensor,
    reconstruction_errors,
    restore_flat,
    run_sweep,
)
from tkvc import AdaptiveQuantizer, TieredKVCompressor
from tkvc.utils import account_tensor_bytes


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    output = tmp_path_factory.mktemp("sweep")
    run_sweep(
        output, seq_lengths=(32,), seeds=(0, 1, 2), heads=2, head_dim=128, warmup=0, repeats=1
    )
    return output


def test_artifacts_and_ratios(sweep):
    data = json.loads((sweep / "sweep.json").read_text())
    with (sweep / "sweep.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(data["runs"]) == 30
    assert (sweep / "summary.md").is_file()
    assert (sweep / "pareto_error_vs_ratio.png").read_bytes().startswith(b"\x89PNG")
    required = {
        "original_bytes",
        "logical_packed_bytes",
        "actual_stored_bytes",
        "metadata_bytes",
        "original_ratio",
        "logical_compression_ratio",
        "actual_compression_ratio",
        "logical_byte_ratio",
        "actual_byte_ratio",
        "quantize_ms",
        "dequantize_ms",
        "relative_l2_error",
        "max_absolute_error",
        "seed",
        "seq_len",
        "method",
        "distribution",
        "effective_bits",
    }
    for row, csv_row in zip(data["runs"], csv_rows):
        assert required <= row.keys() and required <= csv_row.keys()
        assert row["original_bytes"] > 0
        assert row["actual_stored_bytes"] >= row["logical_packed_bytes"]
        assert float(csv_row["actual_stored_bytes"]) == row["actual_stored_bytes"]
        assert math.isfinite(row["relative_l2_error"])
        assert math.isfinite(row["max_absolute_error"])
        if row["method"] != "fp16":
            assert row["metadata_bytes"] > 0
        else:
            assert row["relative_l2_error"] == 0
    for distribution in ("gaussian", "channel_outliers"):
        for seed in (0, 1, 2):
            rows = {
                r["method"]: r
                for r in data["runs"]
                if r["distribution"] == distribution and r["seed"] == seed
            }
            assert rows["flat_4bit"]["logical_byte_ratio"] < rows["fp16"]["logical_byte_ratio"]
            assert rows["flat_4bit"]["actual_byte_ratio"] < rows["fp16"]["actual_byte_ratio"]
    assert all(c["seed_count"] == 3 for c in data["cells"])


@pytest.mark.parametrize("distribution", ["gaussian", "channel_outliers"])
def test_seeded_data_and_precision_error(distribution):
    original, channels = make_tensor(128, distribution, 17, heads=2)
    repeated, repeated_channels = make_tensor(128, distribution, 17, heads=2)
    assert torch.equal(original, repeated)
    assert channels == repeated_channels
    errors = {}
    for bits in (2, 8):
        q, meta = flat_affine(original, bits)
        errors[bits] = reconstruction_errors(original, restore_flat(q, meta))["relative_l2_error"]
        assert math.isfinite(errors[bits])
    assert errors[2] > errors[8]


def test_metadata_storage_and_shared_references():
    original = torch.zeros(1, 2, 16, 32, dtype=torch.float16)
    q, meta = AdaptiveQuantizer()._quantize_uniform(original, bits=4)
    report = account_tensor_bytes(original, q, meta, 4)
    tensor_metadata = sum(t.numel() * t.element_size() for t in (meta.scale, meta.zero_point))
    assert report["metadata_bytes"] > tensor_metadata > 0
    assert report["logical_packed_bytes"] == (q.numel() * 4 + 7) // 8 + report["metadata_bytes"]
    assert (
        report["actual_stored_bytes"]
        == q.untyped_storage().nbytes() + sys.getsizeof(q) + report["metadata_bytes"]
    )
    assert report["actual_stored_bytes"] >= report["logical_packed_bytes"]
    # A view retains its complete backing storage; repeated references count once.
    backing = torch.zeros(4096)
    view = backing[:1]
    shared = account_tensor_bytes(original, q, [view, view], 4)
    assert (
        shared["metadata_bytes"]
        == sys.getsizeof([view, view]) + sys.getsizeof(view) + backing.untyped_storage().nbytes()
    )


def test_stats_include_outer_metadata_and_accumulate():
    model = TieredKVCompressor(torch.nn.Linear(1, 1))
    key = torch.zeros(1, 2, 16, 32, dtype=torch.float16)
    qk, qv, meta = model.compress_kv_cache(key, key.clone(), 0)
    expected = account_tensor_bytes(
        (key, key), (qk, qv), meta, (meta["key_meta"].bits, meta["value_meta"].bits)
    )
    stats = model.get_stats()
    for name in ("original_bytes", "logical_packed_bytes", "actual_stored_bytes", "metadata_bytes"):
        assert getattr(stats, name) == expected[name]
    assert stats.actual_stored_bytes >= stats.logical_packed_bytes
    assert stats.logical_packed_bytes > stats.compressed_bytes
    assert stats.actual_compression_ratio == stats.original_bytes / stats.actual_stored_bytes
    old_actual = stats.actual_stored_bytes
    model.compress_kv_cache(key, key.clone(), 0)
    assert stats.actual_stored_bytes > old_actual
    model.reset_stats()
    assert model.get_stats().actual_stored_bytes == 0


def test_block_padding_and_invalid_input():
    tensor = torch.zeros(129, dtype=torch.float16)
    q, meta = AdaptiveQuantizer().quantize_blockwise(tensor, block_size=128, bits=4)
    report = account_tensor_bytes(tensor, q, meta, 4)
    assert report["logical_payload_bytes"] == 128  # 256 stored codes, including padding.
    assert report["actual_stored_bytes"] >= report["logical_packed_bytes"]
    with pytest.raises(ValueError):
        account_tensor_bytes(tensor, q, meta, 0)
    with pytest.raises(ValueError):
        account_tensor_bytes(torch.empty(0), torch.empty(0), None, 4)


def test_adaptive_effective_bits():
    for length, expected in [(512, 4), (2048, 3), (8192, 2)]:
        x, _ = make_tensor(length, "gaussian", 0, heads=1, head_dim=8)
        q, meta = BASELINES["upstream_adaptive"].encode(x)
        assert BASELINES["upstream_adaptive"].bits(meta) == expected
        assert q.dtype == torch.uint8
