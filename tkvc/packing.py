from __future__ import annotations

from typing import Tuple

import torch

SUPPORTED_BITS = (2, 3, 4, 8)


def _as_uint8(values: torch.Tensor) -> torch.Tensor:
    if values.dtype != torch.uint8:
        values = values.to(torch.uint8)
    return values.reshape(-1)


def pack_quantized_values(values: torch.Tensor, bits: int) -> Tuple[torch.Tensor, int]:
    values = _as_uint8(values)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit width: {bits}")

    if bits == 8:
        return values.clone(), 0

    device = values.device

    if bits == 4:
        pad_len = (-values.numel()) % 2
        if pad_len:
            values = torch.cat([values, torch.zeros(pad_len, dtype=torch.uint8, device=device)])
        pairs = values.view(-1, 2).to(torch.int32)
        packed = (pairs[:, 0] | (pairs[:, 1] << 4)).to(torch.uint8)
        return packed, pad_len

    if bits == 2:
        pad_len = (-values.numel()) % 4
        if pad_len:
            values = torch.cat([values, torch.zeros(pad_len, dtype=torch.uint8, device=device)])
        quads = values.view(-1, 4).to(torch.int32)
        packed = (
            quads[:, 0]
            | (quads[:, 1] << 2)
            | (quads[:, 2] << 4)
            | (quads[:, 3] << 6)
        ).to(torch.uint8)
        return packed, pad_len

    pad_len = (-values.numel()) % 8
    if pad_len:
        values = torch.cat([values, torch.zeros(pad_len, dtype=torch.uint8, device=device)])
    octs = values.view(-1, 8).to(torch.int32)
    packed24 = (
        octs[:, 0]
        | (octs[:, 1] << 3)
        | (octs[:, 2] << 6)
        | (octs[:, 3] << 9)
        | (octs[:, 4] << 12)
        | (octs[:, 5] << 15)
        | (octs[:, 6] << 18)
        | (octs[:, 7] << 21)
    )
    packed = torch.stack(
        [
            packed24 & 0xFF,
            (packed24 >> 8) & 0xFF,
            (packed24 >> 16) & 0xFF,
        ],
        dim=1,
    ).to(torch.uint8)
    return packed.reshape(-1), pad_len


def unpack_quantized_values(
    packed: torch.Tensor,
    bits: int,
    original_numel: int,
    pad_len: int = 0,
) -> torch.Tensor:
    packed = _as_uint8(packed)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit width: {bits}")

    if bits == 8:
        values = packed
    elif bits == 4:
        bytes_ = packed.to(torch.int32)
        values = torch.stack([bytes_ & 0x0F, bytes_ >> 4], dim=1).reshape(-1).to(torch.uint8)
    elif bits == 2:
        bytes_ = packed.to(torch.int32)
        values = torch.stack(
            [bytes_ & 0x03, (bytes_ >> 2) & 0x03, (bytes_ >> 4) & 0x03, bytes_ >> 6],
            dim=1,
        ).reshape(-1).to(torch.uint8)
    else:
        triples = packed.view(-1, 3).to(torch.int32)
        chunk = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = torch.stack(
            [
                (chunk >> 0) & 0x07,
                (chunk >> 3) & 0x07,
                (chunk >> 6) & 0x07,
                (chunk >> 9) & 0x07,
                (chunk >> 12) & 0x07,
                (chunk >> 15) & 0x07,
                (chunk >> 18) & 0x07,
                (chunk >> 21) & 0x07,
            ],
            dim=1,
        ).reshape(-1).to(torch.uint8)

    if pad_len:
        values = values[:-pad_len]
    return values[:original_numel]
