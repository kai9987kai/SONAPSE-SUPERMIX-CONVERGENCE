from __future__ import annotations

import numpy as np


def linear_cka(X, Y) -> float:
    X, Y = X - X.mean(0), Y - Y.mean(0)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / max(den, 1e-12))


def relative_error(pred, Y) -> float:
    return float(((pred - Y) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12))


def retrieval(Q, G, ks=(1, 5)):
    """Row i of Q should retrieve row i of G (cosine). Chance R@1 = 1/len(G)."""
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    S = Qn @ Gn.T
    rank = (S > np.diag(S)[:, None]).sum(1)  # number of items scoring strictly higher
    return {f"R@{k}": float((rank < k).mean()) for k in ks}


def knn_overlap(X, Y, k=10) -> float:
    """Mutual k-NN overlap (neighbourhood preservation)."""
    def nn(Z):
        D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        return np.argsort(D, 1)[:, :k]
    a, b = nn(X), nn(Y)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))
