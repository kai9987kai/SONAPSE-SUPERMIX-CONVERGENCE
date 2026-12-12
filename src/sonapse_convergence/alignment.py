"""Latent alignment: orthogonal Procrustes (primary), ridge/linear, CCA diagnostics.
All adapters are fit on a *calibration* split that is disjoint from test states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Adapter:
    kind: str
    W: np.ndarray       # (d_in, d_out)
    mu_x: np.ndarray
    mu_y: np.ndarray

    def __call__(self, X):
        return (X - self.mu_x) @ self.W + self.mu_y

    @property
    def n_params(self):
        return self.W.size + self.mu_x.size + self.mu_y.size


def fit_procrustes(X, Y, scale=True) -> Adapter:
    """R* = argmin ||XR-Y||_F s.t. R^T R = I (+ one isotropic scalar if scale=True)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    R = U @ Vt
    s = S.sum() / max((Xc ** 2).sum(), 1e-12) if scale else 1.0
    return Adapter("procrustes", R * s, mx, my)


def fit_ridge(X, Y, lam=1e-2) -> Adapter:
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    W = np.linalg.solve(Xc.T @ Xc + lam * len(X) * np.eye(X.shape[1]), Xc.T @ Yc)
    return Adapter("ridge", W, mx, my)


def fit_random(X, Y, rng) -> Adapter:
    """Control: random orthogonal map with matched scale."""
    d = X.shape[1]
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sqrt(((Y - Y.mean(0)) ** 2).sum() / max(((X - X.mean(0)) ** 2).sum(), 1e-12))
    return Adapter("random", Q * s, X.mean(0), Y.mean(0))


def cca_corrs(X, Y, reg=1e-3):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    n = len(X)

    def inv_sqrt(C):
        w, V = np.linalg.eigh(C)
        return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-12))) @ V.T

    # scale-relative ridge (an absolute ridge swamped tiny-scale JEPA latents in the pilot, giving CCA≈0)
    Cx = Xc.T @ Xc / n
    Cy = Yc.T @ Yc / n
    Cx = Cx + reg * np.trace(Cx) / X.shape[1] * np.eye(X.shape[1])
    Cy = Cy + reg * np.trace(Cy) / Y.shape[1] * np.eye(Y.shape[1])
    M = inv_sqrt(Cx) @ (Xc.T @ Yc / n) @ inv_sqrt(Cy)
    return np.clip(np.linalg.svd(M, compute_uv=False), 0, 1)
