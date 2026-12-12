"""Experiment orchestration. Phase 1/2 (convergence + controls), Phase 3 (cross-architecture),
Phase 5 (compression). Each (config, seed) result is written atomically to JSON and skipped
on re-run (checkpoint resumption)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import alignment as AL
from . import compression as CP
from . import metrics as M
from .encoders import build_encoder, embed, n_params
from .environments import HOLDOUT_FAMILY, TRAIN_FAMILIES, build_pool, layout_keys
from .jepa import collapse_report, train_jepa, train_joint, train_supervised
from .observations import onehot, symbolic, vision
from .policy import (expert_labels, expert_rollout_rate, random_rollout_rate, rollout,
                     train_policy)
from .utils import dump_json, set_seed

CONFIGS = {
    "smoke": dict(n_train=300, n_calib=80, n_test=60, steps=30, bc_steps=60, episodes=20, k=16, bs=64, n_bc=100),
    "pilot": dict(n_train=2500, n_calib=400, n_test=300, steps=500, bc_steps=2000, episodes=150, k=24, bs=128, n_bc=10000),
    "pilot_long": dict(n_train=2500, n_calib=400, n_test=300, steps=2500, bc_steps=2000, episodes=150, k=24, bs=128, n_bc=10000),
}
CONDITIONS = ["good", "temporal", "noise_aug", "shift_aug", "shuffled", "supervised", "random", "joint"]
ROOT = Path(__file__).resolve().parents[2]
CALIB_BASE, TEST_OOD_BASE, TEST_ID_BASE = 8_000_000, 9_000_000, 9_500_000


def build_pools(seed, cfg):
    tr = build_pool(TRAIN_FAMILIES, range(seed * 1_000_000, seed * 1_000_000 + cfg["n_train"]))
    forbid = layout_keys(tr)
    ca = build_pool(TRAIN_FAMILIES, range(CALIB_BASE, CALIB_BASE + cfg["n_calib"] * 2), forbid)[: cfg["n_calib"]]
    forbid |= layout_keys(ca)
    ood = build_pool((HOLDOUT_FAMILY,), range(TEST_OOD_BASE, TEST_OOD_BASE + cfg["n_test"] * 2), forbid)[: cfg["n_test"]]
    iid = build_pool(TRAIN_FAMILIES, range(TEST_ID_BASE, TEST_ID_BASE + cfg["n_test"] * 2), forbid)[: cfg["n_test"]]
    forbid |= layout_keys(ood) | layout_keys(iid)
    bc = build_pool(TRAIN_FAMILIES, range(seed * 1_000_000 + 500_000, seed * 1_000_000 + 500_000 + cfg["n_bc"] * 2),
                    forbid)[: cfg["n_bc"]]  # larger pool used ONLY to fit the frozen policy head
    pools = dict(train=tr, calib=ca, test_ood=ood, test_id=iid, bc=bc)
    k = {n: layout_keys(p) for n, p in pools.items()}
    names = list(k)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (k[names[i]] & k[names[j]]), f"leakage {names[i]}/{names[j]}"
    return pools


def eval_views(states, rng):
    oh = onehot(states)
    return symbolic(oh, rng, occ=0.0), vision(oh, rng, occ=0.0)


def latents_fn(enc_sym=None, enc_vis=None, adapter=None):
    """Builds a closed-loop latent function. If enc_vis is given, uses vision (+adapter)."""
    def f(states):
        oh = onehot(states)
        rng = np.random.default_rng(len(states))
        if enc_vis is not None:
            z = embed(enc_vis, vision(oh, rng, occ=0.0))
            return adapter(z) if adapter is not None else z
        return embed(enc_sym, symbolic(oh, rng, occ=0.0))
    return f


def train_condition(cond, arch, seed, cfg, pools, rng, enc_vis=None):
    k = cfg["k"]
    A = build_encoder(arch, k)
    set_seed(seed * 7919 + 1)  # independent init for the second encoder
    B = enc_vis if enc_vis is not None else build_encoder("cnn", k)
    tr, steps, bs = pools["train"], cfg["steps"], cfg["bs"]
    t0 = time.time()
    if cond == "random":
        pass
    elif cond == "supervised":
        train_supervised(A, "sym", tr, steps, bs, rng, k)
        if enc_vis is None:
            train_supervised(B, "vis", tr, steps, bs, rng, k)
    elif cond == "joint":
        train_joint(A, B, tr, steps, bs, rng)
    else:
        train_jepa(A, "sym", cond, tr, steps, bs, rng)
        if enc_vis is None:
            train_jepa(B, "vis", cond, tr, steps, bs, rng)
    return A, B, time.time() - t0


def evaluate_pair(A, B, pools, cfg, rng, bc_states_labels):
    """Alignment + frozen-policy transfer. Policy is trained on A only; B reaches it via an adapter."""
    out = {}
    sym_c, vis_c = eval_views(pools["calib"], rng)
    ZA_c, ZB_c = embed(A, sym_c), embed(B, vis_c)
    ad = AL.fit_procrustes(ZB_c, ZA_c)
    ad_ridge = AL.fit_ridge(ZB_c, ZA_c)
    ad_shuf = AL.fit_procrustes(ZB_c[rng.permutation(len(ZB_c))], ZA_c)  # mismatched calibration pairs
    ad_rand = AL.fit_random(ZB_c, ZA_c, rng)

    for split in ("test_ood", "test_id"):
        sym_t, vis_t = eval_views(pools[split], rng)
        ZA, ZB = embed(A, sym_t), embed(B, vis_t)
        r = dict(
            cka=M.linear_cka(ZA, ZB),
            procrustes_rel_err=M.relative_error(ad(ZB), ZA),
            ridge_rel_err=M.relative_error(ad_ridge(ZB), ZA),
            shuffled_calib_rel_err=M.relative_error(ad_shuf(ZB), ZA),
            cca_mean=float(AL.cca_corrs(ZA, ZB).mean()),
            knn10=M.knn_overlap(ZA, ad(ZB)),
            eff_rank_A=collapse_report(ZA, A_k(A))["effective_rank"],
            eff_rank_B=collapse_report(ZB, A_k(A))["effective_rank"],
            collapsed=bool(collapse_report(ZA, A_k(A))["collapsed"] or collapse_report(ZB, A_k(A))["collapsed"]),
            chance_R1=1.0 / len(ZA),
        )
        for name, a in (("procrustes", ad), ("ridge", ad_ridge), ("shuffled_calib", ad_shuf), ("random_map", ad_rand)):
            for kk, v in M.retrieval(a(ZB), ZA).items():
                r[f"{name}_{kk}"] = v
        out[split] = r

    # frozen policy trained on A, evaluated closed-loop
    Zbc = embed(A, symbolic(onehot(bc_states_labels[0]), rng, occ=0.1))
    ybc = bc_states_labels[1]
    pol, bc_acc = train_policy(Zbc, ybc, cfg["bc_steps"], rng)
    out["bc_train_acc"] = bc_acc
    n_ep = cfg["episodes"]
    for split in ("test_ood", "test_id"):
        eps = pools[split][:n_ep]
        native = rollout(eps, latents_fn(enc_sym=A), pol)
        trans = rollout(eps, latents_fn(enc_vis=B, adapter=ad), pol)
        trans_shuf = rollout(eps, latents_fn(enc_vis=B, adapter=ad_shuf), pol)
        trans_rand = rollout(eps, latents_fn(enc_vis=B, adapter=ad_rand), pol)
        out[split].update(
            native_success=native["success"], transfer_success=trans["success"],
            transfer_hazard=trans["hazard"], shuffled_calib_transfer_success=trans_shuf["success"],
            random_map_transfer_success=trans_rand["success"],
            retention=trans["success"] / native["success"] if native["success"] > 0 else float("nan"),
        )
    out["_objs"] = dict(adapter=ad, policy=pol)
    return out


def A_k(enc):
    """Latent dimensionality = output width of the encoder's last Linear layer."""
    last = [m for m in enc.modules() if isinstance(m, torch.nn.Linear)][-1]
    return last.out_features


def reference_baselines(pools, cfg, rng):
    eps = {s: pools[s][: cfg["episodes"]] for s in ("test_ood", "test_id")}
    res = {s: dict(expert=expert_rollout_rate(e), random_policy=random_rollout_rate(e, rng)) for s, e in eps.items()}
    # direct raw-symbolic policy (no encoder): upper reference for what a policy can do from raw state
    tr = pools["bc"]
    y = expert_labels(tr)
    X = symbolic(onehot(tr), rng, occ=0.1)
    pol, acc = train_policy(X, y, cfg["bc_steps"], rng)
    for s, e in eps.items():
        def f(states):
            return symbolic(onehot(states), np.random.default_rng(0), occ=0.0)
        res[s]["raw_symbolic_policy"] = rollout(e, f, pol)["success"]
    return res


def run_phase12(seed, cfg_name="pilot", arch="mlp", conditions=None, out_dir=None, compress=True, force=False):
    cfg = CONFIGS[cfg_name]
    out_dir = Path(out_dir or ROOT / "experiments" / "results" / cfg_name)
    path = out_dir / f"phase12_{arch}_seed{seed}.json"
    if path.exists() and not force:
        return __import__("json").load(open(path))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pools = build_pools(seed, cfg)
    bc = (pools["bc"], expert_labels(pools["bc"]))
    res = dict(seed=seed, arch=arch, config=cfg_name, cfg=cfg, conditions={}, n_pools={k: len(v) for k, v in pools.items()})
    res["reference"] = reference_baselines(pools, cfg, rng)
    for cond in (conditions or CONDITIONS):
        set_seed(seed * 31 + CONDITIONS.index(cond))
        rng_c = np.random.default_rng(seed * 31 + CONDITIONS.index(cond))
        A, B, dt = train_condition(cond, arch, seed, cfg, pools, rng_c)
        ev = evaluate_pair(A, B, pools, cfg, rng_c, bc)
        objs = ev.pop("_objs")
        ev["train_seconds"] = dt
        ev["params_A"], ev["params_B"] = n_params(A), n_params(B)
        ev["adapter_params"] = objs["adapter"].n_params
        res["conditions"][cond] = ev
        if cond == "good" and compress:
            res["compression"] = run_compression(A, B, objs["policy"], pools, cfg, rng_c, ev)
            res["latent_sample"] = latent_sample(A, B, objs["adapter"], pools, rng_c)
            ck = ROOT / "checkpoints" / cfg_name
            ck.mkdir(parents=True, exist_ok=True)
            torch.save(dict(A=A.state_dict(), B=B.state_dict(), policy=objs["policy"].state_dict(),
                            adapter_W=objs["adapter"].W, mu_x=objs["adapter"].mu_x, mu_y=objs["adapter"].mu_y,
                            arch=arch, k=cfg["k"]), ck / f"good_{arch}_seed{seed}.pt")
    dump_json(res, path)
    return res


def latent_sample(A, B, ad, pools, rng, n=120):
    sym_t, vis_t = eval_views(pools["test_ood"][:n], rng)
    ZA, ZB = embed(A, sym_t), embed(B, vis_t)
    mu = ZA.mean(0)
    U, S, Vt = np.linalg.svd(ZA - mu, full_matrices=False)
    proj = lambda Z: ((Z - mu) @ Vt[:2].T).round(4).tolist()
    return dict(A=proj(ZA), B_raw=proj(ZB), B_aligned=proj(ad(ZB)))


def run_compression(A, B, pol, pools, cfg, rng, base):
    """Quantise BOTH encoders, refit the adapter on calibration data, re-measure."""
    out = {}
    sym_c, vis_c = eval_views(pools["calib"], rng)
    sym_t, vis_t = eval_views(pools["test_ood"], rng)
    eps = pools["test_ood"][: cfg["episodes"]]
    for bits in (32, 8, 4, 2):
        qA = A if bits == 32 else CP.quantize_model(A, bits)
        qB = B if bits == 32 else CP.quantize_model(B, bits)
        ad = AL.fit_procrustes(embed(qB, vis_c), embed(qA, sym_c))
        ZA, ZB = embed(qA, sym_t), embed(qB, vis_t)
        succ = rollout(eps, latents_fn(enc_vis=qB, adapter=ad), pol)["success"]
        pbytes = sum(p.numel() for p in pol.parameters()) * 2
        enc_b = CP.packed_bytes(qB, bits) if bits < 32 else sum(p.numel() for p in B.parameters()) * 4
        out[str(bits)] = dict(
            R1=M.retrieval(ad(ZB), ZA)["R@1"], cka=M.linear_cka(ZA, ZB), transfer_success=succ,
            package_bytes_vision_path=enc_b + ad.n_params * 2 + pbytes,
            encoder_B_bytes=enc_b, adapter_bytes=ad.n_params * 2, policy_bytes=pbytes,
        )
    return out


def run_arch_matrix(seed, cfg_name="pilot", out_dir=None, force=False):
    """Phase 3: symbolic encoders {mlp,gru,sparse} x vision CNN; also sym-sym alignment."""
    cfg = CONFIGS[cfg_name]
    out_dir = Path(out_dir or ROOT / "experiments" / "results" / cfg_name)
    path = out_dir / f"phase3_seed{seed}.json"
    if path.exists() and not force:
        return __import__("json").load(open(path))
    set_seed(seed)
    rng = np.random.default_rng(seed + 555)
    pools = build_pools(seed, cfg)
    bc = (pools["bc"], expert_labels(pools["bc"]))
    res = dict(seed=seed, config=cfg_name, archs={}, sym_sym_cka={})
    B = None
    syms = {}
    for arch in ("mlp", "gru", "sparse"):
        set_seed(seed * 17 + len(arch))
        A, B, dt = train_condition("good", arch, seed, cfg, pools, np.random.default_rng(seed + len(arch)), enc_vis=B)
        ev = evaluate_pair(A, B, pools, cfg, rng, bc)
        ev.pop("_objs")
        ev["params_A"], ev["train_seconds_A"] = n_params(A), dt
        res["archs"][arch] = ev
        syms[arch] = A
    sym_t, _ = eval_views(pools["test_ood"], rng)
    Z = {a: embed(m, sym_t) for a, m in syms.items()}
    for a in Z:
        for b in Z:
            if a < b:
                ad = AL.fit_procrustes(Z[a], Z[b])
                res["sym_sym_cka"][f"{a}-{b}"] = dict(cka=M.linear_cka(Z[a], Z[b]),
                                                       R1=M.retrieval(ad(Z[a]), Z[b])["R@1"])
    res["params_B"] = n_params(B)
    dump_json(res, path)
    return res
