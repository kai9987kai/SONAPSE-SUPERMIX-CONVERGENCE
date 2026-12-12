from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)


def effective_rank(Z: np.ndarray) -> float:
    sv = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
    p = sv ** 2 / max((sv ** 2).sum(), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def summarize(x):
    """mean, std, 95% t-CI over seeds."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return dict(mean=m, std=0.0, ci_lo=m, ci_hi=m, n=n)
    sd = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return dict(mean=m, std=sd, ci_lo=m - h, ci_hi=m + h, n=n)


def paired(a, b):
    """Paired comparison a-b over seeds: mean diff, Cohen's d_z, paired t p-value."""
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or d.std(ddof=1) == 0:
        return dict(mean_diff=float(d.mean()), d_z=float("nan"), p=float("nan"), n=len(d))
    t = stats.ttest_1samp(d, 0.0)
    return dict(mean_diff=float(d.mean()), d_z=float(d.mean() / d.std(ddof=1)),
                p=float(t.pvalue), n=len(d))


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
