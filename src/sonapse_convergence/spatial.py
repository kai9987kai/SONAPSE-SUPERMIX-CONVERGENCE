"""Spatial-latent variant (v2). Latent = C-channel feature map on the NxN grid (a shared coordinate
frame by construction; the remaining ambiguity is a channel-space rotation, fixed by one CxC orthogonal
adapter applied at every cell). Frozen capability head = small CNN policy on the latent map.
Motivation: the v1 vector-latent + MLP policy had no task headroom (see reports/NEGATIVE_RESULTS.md)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import metrics as M
from .environments import N, N_ACTIONS, build_pool
from .experiments import CONFIGS, ROOT, build_pools
from .jepa import whiten_pair
from .observations import KINDS, make_cross_pair, make_pair, onehot, symbolic, view, vision
from .policy import expert_labels, expert_rollout_rate, random_rollout_rate, rollout
from .utils import dump_json, effective_rank, set_seed

C_DEFAULT = 8
SP_CONDITIONS = ["good", "temporal", "noise_aug", "shuffled", "supervised", "random", "joint", "good_irw", "good_cb",
                 "good_pc", "good_pc_irw", "good_pc_cb", "joint_pc", "good_pc_rec", "good_pc_irw_rec", "ae_irw"]
# ae_irw   : CONTROL for *_rec: the same rarity-weighted cell reconstruction with NO JEPA term (autoencoder)
# *_rec    : + LABEL-FREE auxiliary: a 1x1-conv decoder reconstructs each cell's own observed input (symbolic:
#            the 5-d cell vector; vision: the 3x3-pixel mean colour) from the latent. NOT pure JEPA any more.
# *_pc     : POSITION-CENTRED whitening: the batch mean at each grid position is removed before whitening, so a
#            feature only counts if it varies with the world state at that position. Without it, 99.9% of the
#            'good' JEPA latent variance was a pure position code (perfectly view-invariant, carries no state)
# good_irw : 'good' views + LABEL-FREE input-rarity weighting of grid positions (see input_rarity_weights)
# good_cb  : 'good' views + CLASS-BALANCED position weights computed from the true cell labels
#            (weak supervision: labels only re-weight positions, they are never prediction targets)
CLASS_NAMES = ["floor", "wall", "resource", "hazard", "agent"]


class SpatialSym(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, c, 1))

    def forward(s, x):
        return s.net(x.view(-1, 5, N, N))


class SpatialVis(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(3, 32, 3, stride=3), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, c, 1))

    def forward(s, x):
        return s.net(x.view(-1, 3, 3 * N, 3 * N))


def build(modality, c):
    return SpatialSym(c) if modality == "sym" else SpatialVis(c)


@torch.no_grad()
def embed_map(enc, x, bs=256):
    enc.eval()
    return np.concatenate([enc(torch.from_numpy(x[i:i + bs])).numpy() for i in range(0, len(x), bs)], 0)


def _flat_pos(Z):  # (B,C,N,N) -> (B*N*N, C)
    return Z.transpose(0, 2, 3, 1).reshape(-1, Z.shape[1])


def weighted_whiten_pair(z1, z2, w, eps=1e-3):
    """Whitening with per-row importance weights w (shared by the two views' rows).
    Same scale-relative ridge as jepa.whiten_pair; w = all-ones reproduces it up to the n/(n-1) factor."""
    z = torch.cat([z1, z2], 0)
    ww = torch.cat([w, w], 0)[:, None] / (2 * w.sum())
    mu = (ww * z).sum(0, keepdim=True)
    zc = z - mu
    cov = (zc * ww).T @ zc
    cov = cov + eps * (torch.trace(cov).detach() / z.shape[1] + 1e-12) * torch.eye(z.shape[1])
    L = torch.linalg.cholesky(cov)
    wz = torch.linalg.solve_triangular(L, zc.T, upper=False).T
    return wz[: len(z1)], wz[len(z1):]


def map_whiten_loss(z1, z2, w=None, pos_center=False):
    c = z1.shape[1]
    if pos_center:  # remove the per-position (across-batch) mean shared by both views
        m = 0.5 * (z1.mean(0, keepdim=True) + z2.mean(0, keepdim=True))
        z1, z2 = z1 - m, z2 - m
    f1, f2 = z1.permute(0, 2, 3, 1).reshape(-1, c), z2.permute(0, 2, 3, 1).reshape(-1, c)
    if w is None:
        w1, w2 = whiten_pair(f1, f2)
        return F.mse_loss(w1, w2) * c
    w1, w2 = weighted_whiten_pair(f1, f2, w)
    return (w * ((w1 - w2) ** 2).sum(1)).sum() / w.sum()


def _cell_codes(x, modality, levels=4):
    """Quantised per-cell input code, computed from the observation ITSELF (no labels)."""
    B = x.shape[0]
    if modality == "sym":
        cell = x.reshape(B, 5, N, N)
    else:
        cell = x.reshape(B, 3, N, 3, N, 3).mean((3, 5))  # mean colour of each 3x3-pixel cell
    q = np.clip(np.rint(cell * levels), -levels, 2 * levels).astype(np.int64) + levels
    code = np.zeros((B, N, N), np.int64)
    for ch in range(cell.shape[1]):
        code = code * (3 * levels + 1) + q[:, ch]
    return code


def input_rarity_weights(x, modality):
    """LABEL-FREE position weights: 1 / (number of cells in the same observation whose quantised local
    input is identical). Rare-looking cells (agent, resources, hazards) get large weight, the dominant
    floor/wall patterns small weight. Returns (B*N*N,) normalised to mean 1, ordered like _flat_pos."""
    code = _cell_codes(x, modality).reshape(x.shape[0], -1)
    w = np.empty(code.shape, np.float32)
    for i in range(len(code)):
        _, inv, cnt = np.unique(code[i], return_inverse=True, return_counts=True)
        w[i] = 1.0 / cnt[inv]
    w = w.reshape(-1)
    return w / w.mean()


def class_balanced_weights(oh):
    """WEAKLY SUPERVISED position weights from true cell labels: inverse batch class frequency."""
    cls = oh.argmax(1).reshape(-1)
    freq = np.bincount(cls, minlength=5).astype(np.float64)
    w = (1.0 / np.maximum(freq, 1))[cls].astype(np.float32)
    return w / w.mean()


class MapAdapter:
    """One CxC map applied at every grid cell."""
    def __init__(self, W, mx, my, kind):
        self.W, self.mx, self.my, self.kind = W, mx, my, kind

    def __call__(self, Z):
        return ((_flat_pos(Z) - self.mx) @ self.W + self.my).reshape(Z.shape[0], N, N, -1).transpose(0, 3, 1, 2).astype(np.float32)

    @property
    def n_params(self):
        return self.W.size + self.mx.size + self.my.size


def fit_map_procrustes(ZB, ZA, scale=True, w=None):
    """Orthogonal (+isotropic scale) map. Optional per-position weights w (len B*N*N, e.g. label-free
    input_rarity_weights of the calibration observations) so rare cells are not swamped by floor/wall."""
    X, Y = _flat_pos(ZB), _flat_pos(ZA)
    w = np.ones(len(X)) if w is None else np.asarray(w, np.float64)
    ww = (w / w.sum())[:, None]
    mx, my = (ww * X).sum(0), (ww * Y).sum(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd((Xc * ww).T @ Yc)
    s = S.sum() / max((ww * Xc ** 2).sum(), 1e-12) if scale else 1.0
    return MapAdapter(U @ Vt * s, mx, my, "procrustes" if w is None else "procrustes_weighted")


def fit_map_ridge(ZB, ZA, w=None, lam=1e-3):
    """General linear CxC map (+bias), optional per-position weights; ridge scaled to the data."""
    X, Y = _flat_pos(ZB), _flat_pos(ZA)
    w = np.ones(len(X)) if w is None else np.asarray(w, np.float64)
    ww = (w / w.sum())[:, None]
    mx, my = (ww * X).sum(0), (ww * Y).sum(0)
    Xc, Yc = X - mx, Y - my
    G = (Xc * ww).T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), (Xc * ww).T @ Yc)
    return MapAdapter(W, mx, my, "ridge" if w is None else "ridge_weighted")


def fit_map_random(ZB, ZA, rng):
    X, Y = _flat_pos(ZB), _flat_pos(ZA)
    Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1],) * 2))
    s = np.sqrt(((Y - Y.mean(0)) ** 2).sum() / max(((X - X.mean(0)) ** 2).sum(), 1e-12))
    return MapAdapter(Q * s, X.mean(0), Y.mean(0), "random")


# ---------------- training -----------------
def cell_inputs(x, modality):
    """Per-cell observed input (B, d, N, N): symbolic 5-d cell vector, vision mean colour of the 3x3 cell."""
    B = x.shape[0]
    return x.reshape(B, 5, N, N) if modality == "sym" else x.reshape(B, 3, N, 3, N, 3).mean((3, 5))


def train_spatial_jepa(enc, modality, kind, states, steps, bs, rng, lr=2e-3, weighting=None, pos_center=False, recon=0.0, jepa=1.0):
    oh = onehot(states)
    dec = None
    nbr = None
    if kind == "temporal":
        from .environments import random_walk
        nbr = onehot([random_walk(s, rng, int(rng.integers(1, 4))) for s in states])
    ps = list(enc.parameters())
    if recon:
        c = [m for m in enc.modules() if isinstance(m, nn.Conv2d)][-1].out_channels
        dec = nn.Conv2d(c, 5 if modality == "sym" else 3, 1)
        ps += list(dec.parameters())
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    enc.train()
    for _ in range(steps):
        idx = rng.integers(0, len(states), bs)
        if kind == "temporal":
            x1, x2 = view(oh[idx], modality, rng), view(nbr[idx], modality, rng)
        else:
            x1, x2 = make_pair(oh[idx], modality, kind, rng)
        w = None
        if weighting == "irw":  # each view's own rarity, averaged over the pair (same positions)
            w = torch.from_numpy(0.5 * (input_rarity_weights(x1, modality) + input_rarity_weights(x2, modality)))
        elif weighting == "cb":
            w = torch.from_numpy(class_balanced_weights(oh[idx]))
        z1, z2 = enc(torch.from_numpy(x1)), enc(torch.from_numpy(x2))
        loss = jepa * map_whiten_loss(z1, z2, w, pos_center) if jepa else torch.zeros(())
        if recon:
            for z, x in ((z1, x1), (z2, x2)):
                tgt = torch.from_numpy(cell_inputs(x, modality))
                err = ((dec(z) - tgt) ** 2).sum(1).reshape(-1)
                loss = loss + recon * 0.5 * ((err * w).sum() / w.sum() if w is not None else err.mean()) / tgt.var(dim=(0, 2, 3)).sum()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(ps, 5.0); opt.step()
    enc.eval()


def train_spatial_joint(ea, eb, states, steps, bs, rng, lr=2e-3, pos_center=False):
    oh = onehot(states)
    ps = list(ea.parameters()) + list(eb.parameters())
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    ea.train(); eb.train()
    for _ in range(steps):
        idx = rng.integers(0, len(states), bs)
        xa, xb = make_cross_pair(oh[idx], rng)
        loss = map_whiten_loss(ea(torch.from_numpy(xa)), eb(torch.from_numpy(xb)), None, pos_center)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ps, 5.0); opt.step()
    ea.eval(); eb.eval()


def train_spatial_supervised(enc, modality, states, steps, bs, rng, c, lr=2e-3):
    """Per-cell class (floor/wall/res/haz/agent) supervision from one view."""
    oh = onehot(states)
    cls = torch.from_numpy(oh.argmax(1))
    head = nn.Conv2d(c, 5, 1)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-4)
    enc.train()
    for _ in range(steps):
        idx = rng.integers(0, len(states), bs)
        x = torch.from_numpy(view(oh[idx], modality, rng))
        loss = F.cross_entropy(head(enc(x)), cls[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()


# ---------------- policy head on latent maps -----------------
class MapPolicy(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.register_buffer("mu", torch.zeros(1, c, 1, 1)); s.register_buffer("sd", torch.ones(1, c, 1, 1))
        ch = [c, 32, 32, 32, 32]
        s.cs = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3, padding=1) for i in range(4)])
        s.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * N * N, 128), nn.GELU(), nn.Linear(128, N_ACTIONS))

    def forward(s, z):
        x = (z - s.mu) / s.sd
        for cv in s.cs:
            x = F.gelu(cv(x))
        return s.fc(x)

    @torch.no_grad()
    def act(s, z):
        return s(torch.as_tensor(z, dtype=torch.float32)).argmax(-1).numpy()


def train_map_policy(Z, y, steps, rng, lr=2e-3, bs=128):
    pol = MapPolicy(Z.shape[1])
    pol.mu.copy_(torch.from_numpy(Z.mean((0, 2, 3), keepdims=True))); pol.sd.copy_(torch.from_numpy(Z.std((0, 2, 3), keepdims=True) + 1e-6))
    Zt, yt = torch.from_numpy(Z.astype(np.float32)), torch.from_numpy(y)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        i = torch.from_numpy(rng.integers(0, len(Z), bs))
        loss = F.cross_entropy(pol(Zt[i]), yt[i]); opt.zero_grad(); loss.backward(); opt.step()
    pol.eval()
    with torch.no_grad():
        acc = float((pol(Zt[:3000]).argmax(-1) == yt[:3000]).float().mean())
    return pol, acc


# ---------------- probe: can A's cell-class readout read aligned B? -----------------
def fit_probe(Z, cls, lam=1e-2):
    X = np.concatenate([_flat_pos(Z), np.ones((Z.shape[0] * N * N, 1))], 1)
    Y = np.eye(5)[cls.reshape(-1)]
    return np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ Y)


def probe_acc(W, Z, cls):
    X = np.concatenate([_flat_pos(Z), np.ones((Z.shape[0] * N * N, 1))], 1)
    return float(((X @ W).argmax(1) == cls.reshape(-1)).mean())


def probe_recall(W, Z, cls):
    """Per-class recall of the cell-class probe (floor, wall, resource, hazard, agent) + balanced accuracy.
    Overall accuracy is dominated by floor/wall; the policy depends on the rare classes."""
    X = np.concatenate([_flat_pos(Z), np.ones((Z.shape[0] * N * N, 1))], 1)
    pred, y = (X @ W).argmax(1), cls.reshape(-1)
    rec = {n: (float((pred[y == k] == k).mean()) if (y == k).any() else float("nan")) for k, n in enumerate(CLASS_NAMES)}
    rec["balanced"] = float(np.nanmean(list(rec.values())))
    return rec


def fit_probe_balanced(Z, cls, lam=1e-2):
    """Class-balanced ridge probe (rows re-weighted by inverse class frequency)."""
    X = np.concatenate([_flat_pos(Z), np.ones((Z.shape[0] * N * N, 1))], 1)
    y = cls.reshape(-1)
    Y = np.eye(5)[y]
    sw = (1.0 / np.maximum(np.bincount(y, minlength=5), 1))[y]
    sw = sw / sw.mean()
    Xw = X * sw[:, None]
    return np.linalg.solve(X.T @ Xw + lam * len(X) * np.eye(X.shape[1]), Xw.T @ Y)


def map_latents_fn(enc, modality, adapter=None):
    def f(states):
        oh = onehot(states)
        x = symbolic(oh, np.random.default_rng(0), occ=0.0) if modality == "sym" else vision(oh, np.random.default_rng(0), occ=0.0)
        z = embed_map(enc, x)
        return adapter(z) if adapter is not None else z
    return f


def eval_pair_spatial(A, B, pools, cfg, rng):
    c = cfg.get("c", C_DEFAULT)
    oh_c = onehot(pools["calib"])
    xv_c = vision(oh_c, rng, occ=0.0)
    ZA_c = embed_map(A, symbolic(oh_c, rng, occ=0.0)); ZB_c = embed_map(B, xv_c)
    cls_c = oh_c.argmax(1)
    wv = input_rarity_weights(xv_c, "vis")  # label-free: from the calibration observations themselves
    perm_c = rng.permutation(len(ZB_c))
    ad_rw = fit_map_ridge(ZB_c, ZA_c, w=wv)
    ad_rw_shuf = fit_map_ridge(ZB_c[perm_c], ZA_c, w=wv.reshape(len(ZB_c), -1)[perm_c].reshape(-1))
    ad_pw = fit_map_procrustes(ZB_c, ZA_c, w=wv)
    ad = fit_map_procrustes(ZB_c, ZA_c)
    ad_shuf = fit_map_procrustes(ZB_c[rng.permutation(len(ZB_c))], ZA_c)
    ad_rand = fit_map_random(ZB_c, ZA_c, rng)
    probeA = fit_probe(ZA_c, cls_c)
    probeB = fit_probe(ZB_c, cls_c)
    bprobeA, bprobeB = fit_probe_balanced(ZA_c, cls_c), fit_probe_balanced(ZB_c, cls_c)

    out = {}
    for split in ("test_ood", "test_id"):
        oh = onehot(pools[split]); cls = oh.argmax(1)
        ZA, ZB = embed_map(A, symbolic(oh, rng, occ=0.0)), embed_map(B, vision(oh, rng, occ=0.0))
        fa, fb, fal = ZA.reshape(len(ZA), -1), ZB.reshape(len(ZB), -1), ad(ZB).reshape(len(ZB), -1)
        sub = rng.choice(len(ZA) * N * N, min(6000, len(ZA) * N * N), replace=False)
        r = dict(cka=M.linear_cka(fa, fb), cka_aligned=M.linear_cka(fa, fal),
                 rel_err=M.relative_error(fal, fa),
                 rel_err_shuffled_calib=M.relative_error(ad_shuf(ZB).reshape(len(ZB), -1), fa),
                 eff_rank_A=effective_rank(_flat_pos(ZA)[sub]), eff_rank_B=effective_rank(_flat_pos(ZB)[sub]),
                 probe_A_native=probe_acc(probeA, ZA, cls), probe_B_native=probe_acc(probeB, ZB, cls),
                 probe_A_on_B_aligned=probe_acc(probeA, ad(ZB), cls),
                 probe_A_on_B_shuffled_calib=probe_acc(probeA, ad_shuf(ZB), cls),
                 probe_A_on_B_random_map=probe_acc(probeA, ad_rand(ZB), cls),
                 probe_majority_baseline=float(np.bincount(cls.reshape(-1), minlength=5).max() / cls.size),
                 chance_R1=1.0 / len(ZA))
        r["recall_A_native"] = probe_recall(bprobeA, ZA, cls)
        r["recall_B_native"] = probe_recall(bprobeB, ZB, cls)
        r["recall_A_on_B_aligned"] = probe_recall(bprobeA, ad(ZB), cls)
        r["recall_A_on_B_random_map"] = probe_recall(bprobeA, ad_rand(ZB), cls)
        r["recall_A_on_B_procrustes_w"] = probe_recall(bprobeA, ad_pw(ZB), cls)
        r["recall_A_on_B_ridge_w"] = probe_recall(bprobeA, ad_rw(ZB), cls)
        r["recall_A_on_B_ridge_w_shuffled_calib"] = probe_recall(bprobeA, ad_rw_shuf(ZB), cls)
        r["collapsed"] = bool(min(r["eff_rank_A"], r["eff_rank_B"]) < 0.1 * c)
        for name, Zq in (("procrustes", ad(ZB)), ("shuffled_calib", ad_shuf(ZB)), ("random_map", ad_rand(ZB))):
            for k, v in M.retrieval(Zq.reshape(len(Zq), -1), fa).items():
                r[f"{name}_{k}"] = v
        out[split] = r
    return out, dict(procrustes=ad, shuffled_calib=ad_shuf, random_map=ad_rand, procrustes_w=ad_pw,
                     ridge_w=ad_rw, ridge_w_shuffled_calib=ad_rw_shuf)


def run_spatial_seed(seed, cfg_name="pilot", conditions=None, out_dir=None, force=False):
    cfg = dict(CONFIGS[cfg_name])
    c = cfg.get("c", C_DEFAULT)
    out_dir = Path(out_dir or ROOT / "experiments" / "results" / f"spatial_{cfg_name}")
    path = out_dir / f"spatial_seed{seed}.json"
    if path.exists() and not force:
        import json
        return json.load(open(path))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pools = build_pools(seed, cfg)
    y_bc = expert_labels(pools["bc"])
    oh_bc = onehot(pools["bc"])
    res = dict(seed=seed, config=cfg_name, cfg=cfg, c=c, conditions={})
    eps = {s: pools[s][: cfg["episodes"]] for s in ("test_ood", "test_id")}
    # references: expert, random walk, and a CNN policy on the oracle one-hot state (headroom check)
    set_seed(seed + 99)
    pol_o, acc_o = train_map_policy(oh_bc, y_bc, cfg["bc_steps"], np.random.default_rng(seed + 99))
    res["reference"] = {s: dict(expert=expert_rollout_rate(e), random_policy=random_rollout_rate(e, rng),
                                oracle_state_cnn_policy=rollout(e, lambda ss: onehot(ss), pol_o)["success"]) for s, e in eps.items()}
    for cond in (conditions or SP_CONDITIONS):
        k = SP_CONDITIONS.index(cond)
        set_seed(seed * 31 + k)
        rc = np.random.default_rng(seed * 31 + k)
        t0 = time.time()
        A, B = build("sym", c), build("vis", c)
        tr, steps, bs = pools["train"], cfg["steps"], cfg["bs"]
        if cond == "random":
            pass
        elif cond == "supervised":
            train_spatial_supervised(A, "sym", tr, steps, bs, rc, c); train_spatial_supervised(B, "vis", tr, steps, bs, rc, c)
        elif cond in ("joint", "joint_pc"):
            train_spatial_joint(A, B, tr, steps, bs, rc, pos_center=cond.endswith("_pc"))
        elif cond == "ae_irw":
            kw = dict(weighting="irw", recon=1.0, jepa=0.0)
            train_spatial_jepa(A, "sym", "good", tr, steps, bs, rc, **kw)
            train_spatial_jepa(B, "vis", "good", tr, steps, bs, rc, **kw)
        elif cond.startswith("good_"):
            tok = cond.split("_")[1:]
            wt = next((t for t in tok if t in ("irw", "cb")), None)
            kw = dict(weighting=wt, pos_center="pc" in tok, recon=1.0 if "rec" in tok else 0.0)
            train_spatial_jepa(A, "sym", "good", tr, steps, bs, rc, **kw)
            train_spatial_jepa(B, "vis", "good", tr, steps, bs, rc, **kw)
        else:
            train_spatial_jepa(A, "sym", cond, tr, steps, bs, rc); train_spatial_jepa(B, "vis", cond, tr, steps, bs, rc)
        dt = time.time() - t0
        ev, ads = eval_pair_spatial(A, B, pools, cfg, rc)
        ad, ad_shuf, ad_rand = ads["procrustes"], ads["shuffled_calib"], ads["random_map"]
        # frozen policy trained on A's latents only
        ZA_bc = embed_map(A, symbolic(oh_bc, rc, occ=0.1))
        pol, bc_acc = train_map_policy(ZA_bc, y_bc, cfg["bc_steps"], rc)
        ev["bc_train_acc"] = bc_acc
        # reference: a policy trained directly on B's own latents (what retraining would achieve)
        pol_b, _ = train_map_policy(embed_map(B, vision(oh_bc, rc, occ=0.1)), y_bc, cfg["bc_steps"], rc)
        for split, e in eps.items():
            nat = rollout(e, map_latents_fn(A, "sym"), pol)
            tr_ = rollout(e, map_latents_fn(B, "vis", ad), pol)
            ev[split].update(
                native_success=nat["success"], transfer_success=tr_["success"], transfer_hazard=tr_["hazard"],
                shuffled_calib_transfer_success=rollout(e, map_latents_fn(B, "vis", ad_shuf), pol)["success"],
                random_map_transfer_success=rollout(e, map_latents_fn(B, "vis", ad_rand), pol)["success"],
                retention=tr_["success"] / nat["success"] if nat["success"] > 0 else float("nan"))
            for nm in ("procrustes_w", "ridge_w", "ridge_w_shuffled_calib"):
                ev[split][f"transfer_success_{nm}"] = rollout(e, map_latents_fn(B, "vis", ads[nm]), pol)["success"]
            ev[split]["vision_native_success"] = rollout(e, map_latents_fn(B, "vis"), pol_b)["success"] if pol_b else None
        ev["train_seconds"] = dt
        ev["adapter_params"] = ad.n_params
        ev["adapter_params_ridge_w"] = ads["ridge_w"].n_params
        ev["params_A"] = sum(p.numel() for p in A.parameters()); ev["params_B"] = sum(p.numel() for p in B.parameters())
        res["conditions"][cond] = ev
        print(f"  seed {seed} {cond}: ood probe_aligned={ev['test_ood']['probe_A_on_B_aligned']:.3f} nat={ev['test_ood']['native_success']:.2f} trans={ev['test_ood']['transfer_success']:.2f} balrecA={ev['test_ood']['recall_A_native']['balanced']:.2f}", flush=True)
    dump_json(res, path)
    return res
