"""JEPA-style training with a hard-whitening anti-collapse objective.

Following the structure of the referenced paper's Prop. 1 (identity predictor, squared
distance between embeddings of two views, embeddings constrained to zero mean / identity
covariance): z -> whiten(z) using the joint batch statistics of both views, then minimise
||w(z1) - w(z2)||^2. This is our practical reproduction of the *objective form*; it is NOT
the paper's LeJEPA/SIGReg training recipe, datasets or scale.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .environments import N
from .observations import make_cross_pair, make_pair, onehot, view
from .utils import effective_rank


def whiten_pair(z1, z2, eps=1e-3):
    z = torch.cat([z1, z2], 0)
    mu = z.mean(0, keepdim=True)
    zc = z - mu
    cov = zc.T @ zc / (len(z) - 1)
    # SCALE-RELATIVE ridge. An absolute ridge lets the encoder "cheat" by shrinking its outputs below eps,
    # which drives the loss to ~0 without any constraint (found in the v2 diagnostic; affected v1 runs too).
    cov = cov + eps * (torch.trace(cov).detach() / z.shape[1] + 1e-12) * torch.eye(z.shape[1])
    L = torch.linalg.cholesky(cov)
    w = torch.linalg.solve_triangular(L, zc.T, upper=False).T
    return w[: len(z1)], w[len(z1):]


def jepa_loss(enc_a, enc_b, x1, x2):
    z1, z2 = enc_a(x1), enc_b(x2)
    w1, w2 = whiten_pair(z1, z2)
    return F.mse_loss(w1, w2) * w1.shape[1]  # = mean ||w1-w2||^2 over batch


def _oh_cache(states):
    return onehot(states)


def train_jepa(enc, modality, kind, states, steps, bs, rng, lr=2e-3, log=None):
    oh_all = _oh_cache(states)
    nbr = None
    if kind == "temporal":  # positives = the same layout a few random agent moves apart
        from .environments import random_walk
        nbr = onehot([random_walk(s, rng, int(rng.integers(1, 4))) for s in states])
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    enc.train()
    hist = []
    for t in range(steps):
        idx = rng.integers(0, len(states), bs)
        if kind == "temporal":
            x1, x2 = view(oh_all[idx], modality, rng), view(nbr[idx], modality, rng)
        else:
            x1, x2 = make_pair(oh_all[idx], modality, kind, rng)
        loss = jepa_loss(enc, enc, torch.from_numpy(x1), torch.from_numpy(x2))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
        opt.step()
        if t % max(1, steps // 20) == 0:
            hist.append((t, float(loss.detach())))
    enc.eval()
    return hist


def train_joint(enc_a, enc_b, states, steps, bs, rng, lr=2e-3):
    """Separate comparison: two encoders trained TOGETHER with cross-modal positives."""
    oh_all = onehot(states)
    opt = torch.optim.AdamW(list(enc_a.parameters()) + list(enc_b.parameters()), lr=lr, weight_decay=1e-4)
    enc_a.train(); enc_b.train()
    for _ in range(steps):
        idx = rng.integers(0, len(states), bs)
        xa, xb = make_cross_pair(oh_all[idx], rng)
        loss = jepa_loss(enc_a, enc_b, torch.from_numpy(xa), torch.from_numpy(xb))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(list(enc_a.parameters()) + list(enc_b.parameters()), 5.0)
        opt.step()
    enc_a.eval(); enc_b.eval()


def train_supervised(enc, modality, states, steps, bs, rng, k, lr=2e-3):
    """Supervised baseline: predict agent row/col and resource/hazard counts from one view."""
    oh_all = onehot(states)
    rows = torch.tensor([s.agent[0] for s in states]); cols = torch.tensor([s.agent[1] for s in states])
    cnt = torch.tensor([[(s.grid == 2).sum(), (s.grid == 3).sum()] for s in states], dtype=torch.float32)
    head = nn.Linear(k, 2 * N + 2)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-4)
    enc.train()
    for _ in range(steps):
        idx = rng.integers(0, len(states), bs)
        x = torch.from_numpy(view(oh_all[idx], modality, rng))
        o = head(enc(x))
        loss = (F.cross_entropy(o[:, :N], rows[idx]) + F.cross_entropy(o[:, N:2 * N], cols[idx])
                + F.mse_loss(o[:, 2 * N:], cnt[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()


def collapse_report(Z: np.ndarray, k: int):
    er = effective_rank(Z)
    return dict(effective_rank=er, collapsed=bool(er < 0.1 * k or np.isnan(Z).any()))
