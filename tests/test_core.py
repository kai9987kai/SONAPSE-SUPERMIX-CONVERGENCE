import numpy as np
import torch

from sonapse_convergence import alignment as AL
from sonapse_convergence import metrics as M
from sonapse_convergence.compression import packed_bytes, quantize_model
from sonapse_convergence.encoders import build_encoder
from sonapse_convergence.environments import (HOLDOUT_FAMILY, N, TRAIN_FAMILIES, build_pool, expert_action,
                                              generate, layout_keys, step)
from sonapse_convergence.experiments import CONFIGS, build_pools
from sonapse_convergence.jepa import whiten_pair
from sonapse_convergence.observations import make_pair, onehot, symbolic, vision


def test_generation_deterministic_and_solvable():
    for fam in ("rect", "circle", "blobs", "maze"):
        a, b = generate(fam, 5), generate(fam, 5)
        assert (a.grid == b.grid).all() and a.agent == b.agent
        assert expert_action(a.grid, a.agent) >= 0


def test_variable_sizes():
    sizes = {generate("rect", s).size for s in range(40)}
    assert len(sizes) >= 3


def test_expert_reaches_resource():
    for s in range(20):
        st = generate("blobs", s)
        for _ in range(60):
            st, status = step(st, expert_action(st.grid, st.agent))
            if status:
                break
        assert status == 1


def test_pools_disjoint_and_maze_heldout():
    p = build_pools(0, CONFIGS["smoke"])
    assert {s.family for s in p["test_ood"]} == {HOLDOUT_FAMILY}
    assert not ({s.family for s in p["train"]} & {HOLDOUT_FAMILY})
    ks = [layout_keys(p[n]) for n in p]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not (ks[i] & ks[j])


def test_observation_shapes_and_no_privileged_info():
    st = [generate("rect", i) for i in range(4)]
    oh = onehot(st)
    rng = np.random.default_rng(0)
    assert symbolic(oh, rng).shape == (4, 500) and vision(oh, rng).shape == (4, 2700)
    # with occlusion 0 and no noise the symbolic view is exactly the one-hot state
    assert np.allclose(symbolic(oh, rng, occ=0.0), oh.reshape(4, -1))


def test_shuffled_pairs_break_correspondence():
    st = [generate("rect", i) for i in range(32)]
    oh = onehot(st)
    x1, x2 = make_pair(oh, "sym", "shuffled", np.random.default_rng(1))
    g1, g2 = make_pair(oh, "sym", "good", np.random.default_rng(1))
    assert np.abs(x1 - x2).mean() > np.abs(g1 - g2).mean()


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 8))
    Q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    ad = AL.fit_procrustes(X, X @ Q, scale=False)
    assert np.allclose(ad.W.T @ ad.W, np.eye(8), atol=1e-6)
    assert M.relative_error(ad(X), X @ Q) < 1e-10


def test_metrics_sane():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 6))
    assert abs(M.linear_cka(X, X) - 1) < 1e-9
    assert M.retrieval(X, X)["R@1"] == 1.0
    assert M.retrieval(X, rng.standard_normal((100, 6)))["R@1"] < 0.2


def test_whitening_identity_cov():
    z1, z2 = torch.randn(256, 8) @ torch.randn(8, 8), torch.randn(256, 8)
    w1, w2 = whiten_pair(z1, z2, eps=1e-6)
    w = torch.cat([w1, w2])
    assert torch.allclose(w.T @ w / (len(w) - 1), torch.eye(8), atol=1e-2)


def test_encoders_forward_all_archs():
    x_sym = torch.rand(3, 500)
    for a in ("mlp", "gru", "sparse"):
        assert build_encoder(a, 12)(x_sym).shape == (3, 12)
    assert build_encoder("cnn", 12)(torch.rand(3, 2700)).shape == (3, 12)


def test_quantization_reduces_bytes_and_preserves_shape():
    m = build_encoder("mlp", 12)
    q = quantize_model(m, 4)
    assert packed_bytes(m, 4) < packed_bytes(m, 8) < packed_bytes(m, 16)
    assert all(a.shape == b.shape for a, b in zip(m.parameters(), q.parameters()))
    assert m(torch.rand(2, 500)).shape == q(torch.rand(2, 500)).shape


def test_whitening_loss_is_scale_invariant():
    """Regression: an absolute ridge let encoders shrink outputs to drive the loss to ~0 (v1 bug)."""
    from sonapse_convergence.jepa import whiten_pair
    torch.manual_seed(0)
    z1, z2 = torch.randn(128, 8), torch.randn(128, 8)
    a1, a2 = whiten_pair(z1, z2)
    b1, b2 = whiten_pair(z1 * 1e-3, z2 * 1e-3)
    assert torch.allclose(a1, b1, atol=1e-3) and torch.allclose(a2, b2, atol=1e-3)


def test_map_adapter_recovers_channel_rotation():
    from sonapse_convergence.spatial import fit_map_procrustes
    rng = np.random.default_rng(0)
    ZB = rng.standard_normal((20, 6, N, N)).astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    ZA = np.einsum("bchw,cd->bdhw", ZB, Q).astype(np.float32)
    ad = fit_map_procrustes(ZB, ZA, scale=False)
    assert np.abs(ad(ZB) - ZA).max() < 1e-4


def test_weighted_whitening_matches_unweighted_with_uniform_weights():
    from sonapse_convergence.spatial import weighted_whiten_pair
    torch.manual_seed(1)
    z1, z2 = torch.randn(256, 6), torch.randn(256, 6)
    a1, _ = whiten_pair(z1, z2)
    b1, _ = weighted_whiten_pair(z1, z2, torch.ones(256))
    assert torch.allclose(a1, b1 * np.sqrt(511 / 512), atol=1e-3)  # n/(n-1) normalisation difference only


def test_position_centring_removes_pure_position_code():
    """Regression: a state-independent position code is perfectly view-invariant and solved the uncentred
    objective (99.9% positional variance in the v2 'good' latents). After centring it carries no signal."""
    from sonapse_convergence.spatial import map_whiten_loss
    torch.manual_seed(2)
    pos = torch.randn(1, 4, N, N).expand(64, 4, N, N)
    noise = lambda: 1e-3 * torch.randn(64, 4, N, N)
    z1, z2 = pos + noise(), pos + noise()
    assert float(map_whiten_loss(z1, z2)) < 0.05           # shortcut: near-zero loss without centring
    assert float(map_whiten_loss(z1, z2, pos_center=True)) > 1.0  # centred: only (independent) noise is left


def test_input_rarity_weights_are_label_free_and_upweight_rare_cells():
    from sonapse_convergence.spatial import input_rarity_weights
    states = build_pool(TRAIN_FAMILIES, range(40))
    oh = onehot(states)
    cls = oh.argmax(1).reshape(-1)
    for modality, x in (("sym", symbolic(oh, np.random.default_rng(0), occ=0.0)),
                        ("vis", vision(oh, np.random.default_rng(0), occ=0.0))):
        w = input_rarity_weights(x, modality)  # computed from x only
        assert abs(w.mean() - 1) < 1e-5
        assert w[cls == 4].mean() > 5 * w[cls <= 1].mean()  # agent >> floor/wall


def test_weighted_ridge_map_recovers_linear_map():
    from sonapse_convergence.spatial import fit_map_ridge
    rng = np.random.default_rng(3)
    ZB = rng.standard_normal((20, 5, N, N)).astype(np.float32)
    W = rng.standard_normal((5, 5))
    ZA = (np.einsum("bchw,cd->bdhw", ZB, W) + 0.5).astype(np.float32)
    ad = fit_map_ridge(ZB, ZA, w=rng.uniform(0.1, 5, 20 * N * N), lam=1e-9)
    assert np.abs(ad(ZB) - ZA).max() < 1e-3
