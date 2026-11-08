"""Seeded CPU-only synthetic baselines; no models or network access required."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from tkvc import AdaptiveQuantizer, Dequantizer
from tkvc.utils import account_tensor_bytes

TIERED_CONFIG = dict(recent_bits=4, mid_bits=3, old_bits=2, windows=(256, 1024, 4096))
DISTRIBUTIONS = ("gaussian", "channel_outliers")


def flat_affine(tensor, bits=8):
    """One min/scale for the entire tensor; 4-bit codes use uint8; 8-bit codes use signed int8."""
    if bits not in (2, 3, 4, 8):
        raise ValueError("Unsupported bit depth")
    work = tensor.float()
    low, high = work.min(), work.max()
    scale = (high - low) / ((1 << bits) - 1)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = ((work - low) / scale).round().clamp(0, (1 << bits) - 1).to(torch.uint8)
    if bits == 8:
        q = (q.to(torch.int16) - 128).to(torch.int8)
        low = low + 128 * scale
    return q, {"scale": scale, "zero_point": low, "bits": bits, "dtype": tensor.dtype}


def restore_flat(q, meta):
    return (q.float() * meta["scale"] + meta["zero_point"]).to(meta["dtype"])


def encode_tiered(tensor):
    quantizer = AdaptiveQuantizer(**TIERED_CONFIG)
    allocation = quantizer.allocate_bits(tensor.shape[2])
    q, meta = quantizer.quantize_adaptive(tensor, allocation)
    return q, {"quantization": meta, "bit_allocation": allocation}


@dataclass(frozen=True)
class Baseline:
    encode: Callable
    decode: Callable
    bits: Callable
    description: str


BASELINES = {
    "fp16": Baseline(
        lambda x: (x.clone(), None),
        lambda q, m: q.clone(),
        lambda m: 16,
        "Uncompressed fp16 control; timed encode/decode each perform a clone.",
    ),
    "flat_int8": Baseline(
        lambda x: flat_affine(x, 8),
        restore_flat,
        lambda m: m["bits"],
        "8-bit affine, one scale and offset per tensor, signed int8 code storage.",
    ),
    "flat_4bit": Baseline(
        lambda x: flat_affine(x, 4),
        restore_flat,
        lambda m: m["bits"],
        "4-bit affine, one scale and offset per tensor, uint8 code storage.",
    ),
    "blockwise_4bit": Baseline(
        lambda x: AdaptiveQuantizer().quantize_blockwise(x, block_size=128, bits=4),
        lambda q, m: Dequantizer().dequantize_blockwise(q, m),
        lambda m: m["bits"],
        "Upstream blockwise affine, block size 128, uint8 code storage.",
    ),
    "upstream_adaptive": Baseline(
        encode_tiered,
        lambda q, m: Dequantizer().dequantize_adaptive(q, m["quantization"]),
        lambda m: m["quantization"].bits,
        "Upstream 4/3/2 allocation, averaged/rounded to a uniform bit depth; "
        "per-last-dimension scales. Not a true per-token tiered implementation.",
    ),
}


def make_tensor(seq_len, distribution, seed, heads=8, head_dim=128):
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unknown distribution: {distribution}")
    if min(seq_len, heads, head_dim) <= 0:
        raise ValueError("Tensor dimensions must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tensor = torch.randn((1, heads, seq_len, head_dim), generator=generator, device="cpu")
    channels = []
    if distribution == "channel_outliers":
        channels = torch.randperm(head_dim, generator=generator)[: min(4, head_dim)].tolist()
        tensor[..., channels] *= 20.0
    return tensor.to(torch.float16), channels


def reconstruction_errors(original, restored):
    difference = original.float() - restored.float()
    norm = torch.linalg.vector_norm(original.float()).item()
    relative = torch.linalg.vector_norm(difference).item() / max(norm, 1e-30)
    maximum = difference.abs().max().item()
    if not math.isfinite(relative) or not math.isfinite(maximum):
        raise ValueError("Non-finite reconstruction error")
    return {"relative_l2_error": relative, "max_absolute_error": maximum}


def measure_cell(tensor, baseline, warmup=2, repeats=5):
    if warmup < 0 or repeats < 1:
        raise ValueError("Require warmup >= 0 and repeats >= 1")
    with torch.inference_mode():
        for _ in range(warmup):
            q, meta = baseline.encode(tensor)
            baseline.decode(q, meta)
        encode_times, decode_times = [], []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            q, meta = baseline.encode(tensor)
            encode_times.append((time.perf_counter_ns() - start) / 1e6)
        for _ in range(repeats):
            start = time.perf_counter_ns()
            restored = baseline.decode(q, meta)
            decode_times.append((time.perf_counter_ns() - start) / 1e6)
        bits = baseline.bits(meta)
        return {
            **account_tensor_bytes(tensor, q, meta, bits),
            **reconstruction_errors(tensor, restored),
            "effective_bits": bits,
            "quantize_ms": statistics.median(encode_times),
            "dequantize_ms": statistics.median(decode_times),
            "quantize_samples_ms": encode_times,
            "dequantize_samples_ms": decode_times,
        }


def aggregate(runs):
    groups = {}
    for row in runs:
        groups.setdefault((row["distribution"], row["seq_len"], row["method"]), []).append(row)
    cells = []
    for (distribution, length, method), rows in groups.items():
        metrics = {}
        for key, value in rows[0].items():
            if isinstance(value, (int, float)) and key not in ("seed", "seq_len"):
                values = [r[key] for r in rows]
                metrics[key] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                }
        cells.append(
            {
                "distribution": distribution,
                "seq_len": length,
                "method": method,
                "seed_count": len(rows),
                "metrics": metrics,
            }
        )
    return sorted(
        cells,
        key=lambda c: (
            DISTRIBUTIONS.index(c["distribution"]),
            c["seq_len"],
            list(BASELINES).index(c["method"]),
        ),
    )


def write_summary(document, path):
    lines = [
        "# Synthetic CPU baseline sweep",
        "",
        "All values below come from sweep.json. Mean ± sample standard deviation across seeds "
        + str(document["config"]["seeds"])
        + ". Timings are per-seed medians of repeated runs.",
        "",
        "O/L/A = original tensor payload / logical packed payload plus metadata / "
        "actual stored objects including metadata. "
        "Byte columns use MiB. L× and A× = O/L and O/A (higher is better); original "
        "compression factor is 1 for every cell. "
        "JSON and CSV also contain reciprocal byte ratios (lower is better), exact "
        "byte counts and metadata bytes.",
        "",
        "Actual storage includes backing storage and Python wrappers/metadata; it "
        "excludes allocator bookkeeping, "
        "opaque C++ headers, temporary buffers and process-wide RSS. No model "
        "quality or generation claims are measured.",
        "",
        "Upstream adaptive averages the requested 4/3/2 tiers; effective bits are "
        "shown. Flat baselines use per-tensor scales; "
        "blockwise uses blocks of 128 and adaptive uses per-row scales. Outliers "
        "scale four last-dimension channels by 20×.",
        "",
        "| Distribution | Seq | Method | Bits | O MiB | L MiB ± SD | A MiB ± SD | "
        "L× ± SD | A× ± SD | Q ms ± SD | DQ ms ± SD | Rel L2 ± SD | Max error ± SD |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in document["cells"]:
        metrics = cell["metrics"]

        def fmt(key, scale=1, digits=3):
            m = metrics[key]
            return f'{m["mean"]/scale:.{digits}f} ± {m["std"]/scale:.{digits}f}'

        values = [
            cell["distribution"],
            str(cell["seq_len"]),
            cell["method"],
            str(int(metrics["effective_bits"]["mean"])),
            f'{metrics["original_bytes"]["mean"]/1024**2:.3f}',
            fmt("logical_packed_bytes", 1024**2),
            fmt("actual_stored_bytes", 1024**2),
            fmt("logical_compression_ratio"),
            fmt("actual_compression_ratio"),
            fmt("quantize_ms"),
            fmt("dequantize_ms"),
            fmt("relative_l2_error", digits=5),
            fmt("max_absolute_error", digits=5),
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n")


def plot_from_json(json_path, output_path):
    """Rendering reads only persisted JSON; never reruns quantization."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    document = json.loads(Path(json_path).read_text())
    lengths = document["config"]["seq_lengths"]
    fig, axes = plt.subplots(2, len(lengths), figsize=(5 * len(lengths), 8), squeeze=False)
    colors = dict(zip(BASELINES, plt.get_cmap("tab10").colors))
    for row_index, distribution in enumerate(DISTRIBUTIONS):
        for col, length in enumerate(lengths):
            ax = axes[row_index, col]
            cells = [
                c
                for c in document["cells"]
                if c["distribution"] == distribution and c["seq_len"] == length
            ]
            points = []
            for cell in cells:
                m = cell["metrics"]
                x, y = m["actual_compression_ratio"], m["relative_l2_error"]
                points.append((x["mean"], y["mean"]))
                ax.errorbar(
                    x["mean"],
                    y["mean"],
                    xerr=x["std"],
                    yerr=y["std"],
                    fmt="o",
                    capsize=3,
                    label=cell["method"],
                    color=colors[cell["method"]],
                )
            frontier = sorted(
                (x, y)
                for x, y in points
                if not any(xx >= x and yy <= y and (xx > x or yy < y) for xx, yy in points)
            )
            if frontier:
                ax.plot(*zip(*frontier), linestyle="--", color="gray", linewidth=1)
            ax.set(
                title=f"{distribution}, seq={length}",
                xlabel="Actual compression factor (higher is smaller)",
                ylabel="Relative L2 error (lower is better)",
            )
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.suptitle(
        "Synthetic CPU error vs actual storage — mean ± seed SD\nDashed lines: "
        "nondominated means; metadata included"
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_sweep(
    output_dir,
    seq_lengths=(512, 2048, 8192),
    seeds=(0, 1, 2),
    heads=8,
    head_dim=128,
    warmup=2,
    repeats=5,
    threads=1,
):
    if not seq_lengths or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require lengths and distinct seeds")
    if threads < 1:
        raise ValueError("Thread count must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    runs = []
    try:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        for distribution in DISTRIBUTIONS:
            for length in seq_lengths:
                for seed in seeds:
                    tensor, channels = make_tensor(length, distribution, seed, heads, head_dim)
                    methods = list(BASELINES)
                    random.Random(seed + length).shuffle(methods)
                    for method in methods:
                        runs.append(
                            {
                                "distribution": distribution,
                                "seq_len": length,
                                "method": method,
                                "seed": seed,
                                "outlier_channels": channels,
                                **measure_cell(tensor, BASELINES[method], warmup, repeats),
                            }
                        )
                print(f"Completed {distribution}, seq={length}", flush=True)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    document = {
        "schema_version": 1,
        "config": {
            "seq_lengths": list(seq_lengths),
            "seeds": list(seeds),
            "heads": heads,
            "head_dim": head_dim,
            "batch_size": 1,
            "dtype": "float16",
            "device": "cpu",
            "threads": threads,
            "warmup": warmup,
            "repeats": repeats,
            "tiered": TIERED_CONFIG,
            "distributions": list(DISTRIBUTIONS),
            "outlier_channel_count": min(4, head_dim),
            "outlier_scale": 20,
            "spread": "sample standard deviation across seed-level measurements",
            "seed_timing": "median of repeats",
            "method_order": "seeded shuffle",
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu": cpu,
            "pip_freeze": subprocess.check_output(
                [sys.executable, "-m", "pip", "freeze"], text=True
            ),
        },
        "baselines": {name: b.description for name, b in BASELINES.items()},
        "accounting": account_tensor_bytes.__doc__,
        "runs": runs,
        "cells": aggregate(runs),
    }
    json_path = output_dir / "sweep.json"
    json_path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    # Derive every presentation from the saved JSON, including CSV and summary.
    saved = json.loads(json_path.read_text())
    with (output_dir / "sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(saved["runs"][0]))
        writer.writeheader()
        for run in saved["runs"]:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, list) else v for k, v in run.items()}
            )
    write_summary(saved, output_dir / "summary.md")
    plot_from_json(json_path, output_dir / "pareto_error_vs_ratio.png")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/results"))
    parser.add_argument(
        "--plot-only", type=Path, help="Render an existing sweep.json without rerunning"
    )
    args = parser.parse_args()
    if args.plot_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plot_from_json(args.plot_only, args.output_dir / "pareto_error_vs_ratio.png")
    else:
        run_sweep(args.output_dir)


if __name__ == "__main__":
    main()
