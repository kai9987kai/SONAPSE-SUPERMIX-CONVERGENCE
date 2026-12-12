"""Post-training weight quantisation (fake-quant for evaluation) + honest packed-size accounting.

Per-row symmetric quantisation of every >=2-D weight to `bits`; 1-D params stay FP16.
This is simulated quantisation (weights are dequantised for evaluation) — it measures
*accuracy under quantisation* and *computes* the packed size; it is not a packed runtime."""
from __future__ import annotations

import copy

import torch


def quantize_model(model, bits: int):
    m = copy.deepcopy(model)
    qmax = max(2 ** (bits - 1) - 1, 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() >= 2:
                w = p.view(p.shape[0], -1)
                scale = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
                p.copy_(((w / scale).round().clamp(-qmax, qmax) * scale).view_as(p))
            else:
                p.copy_(p.half().float())
    return m


def packed_bytes(model, bits: int) -> int:
    total = 0
    for _, p in model.named_parameters():
        if p.dim() >= 2:
            rows = p.shape[0]
            total += int((p.numel() * bits + 7) // 8) + rows * 2  # packed ints + FP16 row scales
        else:
            total += p.numel() * 2
    for _, b in model.named_buffers():
        # fixed connectivity masks / sign vectors are {0,1} or {-1,1}: 1 bit each when packed
        binary = bool(((b == 0) | (b == 1) | (b == -1)).all())
        total += (b.numel() + 7) // 8 if binary else b.numel() * 2
    return total
