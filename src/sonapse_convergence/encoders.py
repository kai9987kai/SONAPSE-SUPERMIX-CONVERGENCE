"""Independent encoders. Symbolic: mlp | gru | sparse (Dale-constrained sparse recurrent).
Vision: cnn. The 'sparse' encoder is connectome-INSPIRED (fixed random sparse mask,
80/20 excitatory/inhibitory columns); it uses no real connectome data."""
from __future__ import annotations

import torch
import torch.nn as nn

from .environments import N
from .observations import SYM_DIM, VIS_SHAPE


class CNNEnc(nn.Module):
    def __init__(s, k):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU())
        s.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.GELU(), nn.Linear(128, k))

    def forward(s, x):
        return s.fc(s.conv(x.view(-1, *VIS_SHAPE)))


class MLPEnc(nn.Module):
    def __init__(s, k):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(SYM_DIM, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, k))

    def forward(s, x):
        return s.net(x)


class GRUEnc(nn.Module):
    def __init__(s, k, h=96):
        super().__init__()
        s.gru = nn.GRU(5 * N, h, batch_first=True)
        s.out = nn.Linear(h, k)

    def forward(s, x):
        seq = x.view(-1, 5, N, N).permute(0, 2, 1, 3).reshape(-1, N, 5 * N)  # rows as time steps
        _, h = s.gru(seq)
        return s.out(h[-1])


class SparseEnc(nn.Module):
    def __init__(s, k, H=192, density=0.10, T=4, seed=1234):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        s.inp = nn.Linear(SYM_DIM, H)
        s.W = nn.Parameter(torch.randn(H, H, generator=g) / (density * H) ** 0.5)
        s.register_buffer("mask", (torch.rand(H, H, generator=g) < density).float())
        sign = torch.ones(H)
        sign[int(0.8 * H):] = -1.0  # last 20% of presynaptic neurons inhibitory (Dale's principle)
        s.register_buffer("sign", sign)
        s.out = nn.Linear(H, k)
        s.T = T

    def forward(s, x):
        Weff = s.W.abs() * s.mask * s.sign[None, :]
        drive = s.inp(x)
        h = torch.tanh(drive)
        for _ in range(s.T):
            h = torch.tanh(drive + 0.5 * (h @ Weff.T))
        return s.out(h)


ARCHS = {"cnn": CNNEnc, "mlp": MLPEnc, "gru": GRUEnc, "sparse": SparseEnc}


def build_encoder(arch: str, k: int) -> nn.Module:
    return ARCHS[arch](k)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def embed(enc: nn.Module, x, bs=512):
    import numpy as np
    enc.eval()
    out = [enc(torch.from_numpy(x[i:i + bs])).numpy() for i in range(0, len(x), bs)]
    return np.concatenate(out, 0)
