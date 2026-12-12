"""Multiple observations of the same underlying state + positive-pair engine.

Both modalities see the *same* information (full grid + agent) minus random
occlusion, so no modality has privileged information. Vision additionally has
per-view nuisance (palette jitter, brightness gain, pixel noise) that is
independent of world state.
"""
from __future__ import annotations

import numpy as np

from .environments import FLOOR, N, WALL, RES, HAZ

PALETTE = np.array([[.85, .85, .80], [.12, .12, .18], [.20, .80, .25],
                    [.85, .20, .20], [.20, .40, .90]], np.float32)
SYM_DIM = 5 * N * N
VIS_SHAPE = (3, 3 * N, 3 * N)
VIS_DIM = int(np.prod(VIS_SHAPE))
KINDS = ("good", "noise_aug", "shift_aug", "shuffled")


def onehot(states) -> np.ndarray:
    """(B,5,N,N): floor, wall, resource, hazard, agent (agent cell overrides)."""
    B = len(states)
    oh = np.zeros((B, 5, N, N), np.float32)
    for i, s in enumerate(states):
        for c in range(4):
            oh[i, c] = (s.grid == c)
        r, c = s.agent
        oh[i, :4, r, c] = 0
        oh[i, 4, r, c] = 1
    return oh


def symbolic(oh, rng, occ=0.1, noise=0.0):
    m = (rng.random((oh.shape[0], 1, N, N)) >= occ).astype(np.float32)
    x = oh * m
    if noise:
        x = x + noise * rng.standard_normal(x.shape).astype(np.float32)
    return x.reshape(len(oh), -1).astype(np.float32)


def vision(oh, rng, occ=0.1, style=0.10, noise=0.05):
    B = oh.shape[0]
    pal = PALETTE[None] + style * rng.standard_normal((B, 5, 3)).astype(np.float32)
    gain = rng.uniform(0.8, 1.2, (B, 1, 1, 1)).astype(np.float32)
    img = np.einsum("bkhw,bkc->bchw", oh, pal) * gain
    m = rng.random((B, 1, N, N)) >= occ
    img = np.where(m, img, 0.5)
    img = img.repeat(3, 2).repeat(3, 3)
    img = img + noise * rng.standard_normal(img.shape)
    return img.reshape(B, -1).astype(np.float32)


def view(oh, modality, rng, occ=0.1):
    return symbolic(oh, rng, occ) if modality == "sym" else vision(oh, rng, occ)


def _roll(oh, rng, maxshift=2):
    out = np.empty_like(oh)
    for i in range(len(oh)):
        dr, dc = rng.integers(-maxshift, maxshift + 1, 2)
        out[i] = np.roll(oh[i], (int(dr), int(dc)), (1, 2))
    return out


def make_pair(oh, modality, kind, rng):
    """Positive-pair engine (within one modality).

    good       two independent observations (independent occlusion + style/noise)
    noise_aug  ONE observation, two additive-noise augmentations (bad view)
    shift_aug  two independent observations, each with a random cell shift (crop-like bad view)
    shuffled   'good' pairs with partner permuted across the batch (wrong positives)
    """
    if kind in ("good", "shuffled"):
        x1, x2 = view(oh, modality, rng), view(oh, modality, rng)
        if kind == "shuffled":
            x2 = x2[rng.permutation(len(x2))]
        return x1, x2
    if kind == "noise_aug":
        b = view(oh, modality, rng)
        s = 0.1
        return (b + s * rng.standard_normal(b.shape).astype(np.float32),
                b + s * rng.standard_normal(b.shape).astype(np.float32))
    if kind == "shift_aug":
        return view(_roll(oh, rng), modality, rng), view(_roll(oh, rng), modality, rng)
    raise ValueError(kind)


def make_cross_pair(oh, rng):
    """Cross-modal positives (used only by the separate joint-training comparison)."""
    return view(oh, "sym", rng), view(oh, "vis", rng)
