# SONAPSE-SUPERMIX-CONVERGENCE — technical report (pilot, v3)

**Status: exploratory CPU pilot.** Independently trained JEPA-style encoders show measurable cross-modal alignment on in-distribution layouts, much weaker on a held-out layout family, and the first frozen-policy transfer above its controls (in-distribution only, 3 seeds) comes from a **reconstruction** objective, not from JEPA. An earlier negative headline from this project was a bug and has been retracted (see `NEGATIVE_RESULTS.md`).

## Question
Can independently trained encoders (symbolic grid vs rendered grid; MLP/GRU/sparse-recurrent vs CNN) develop latents that a small orthogonal adapter aligns well enough to reuse a frozen capability head?

## Built and tested (17 unit tests)
Procedural variable-size worlds with a held-out maze family and leakage-checked pools; two modalities of the same full state; a positive-pair engine (good, noise-aug, shift-aug, shuffled, temporal, cross-modal); whitened-JEPA training (the *form* of the referenced paper's Prop. 1, not its recipe or scale); Procrustes/ridge/random adapters fit on a separate calibration pool; CKA, retrieval, CCA, collapse checks; frozen-policy rollouts; simulated quantisation; a second **spatial-latent** design (C=8 map per grid cell, per-cell orthogonal adapter, conv policy head, cell-class probe); v3 adds position-centred and importance-weighted whitening, label-free input-rarity weights, a per-cell reconstruction auxiliary, rarity-weighted Procrustes/ridge adapters, per-class probe recall, and a policy trained on B's own latents as a retraining reference.

## Main results (v1 vector latents, 5 seeds; mean R@1, chance 0.003)
| condition | ID CKA | ID R@1 | OOD CKA | OOD R@1 |
|---|---|---|---|---|
| JEPA good views (independent) | 0.78 | **0.257** | 0.75 | **0.039** |
| JEPA temporal pairs | 0.74 | 0.254 | 0.80 | 0.040 |
| JEPA shuffled (wrong) pairs | 0.32 | 0.004 | 0.37 | 0.006 |
| random frozen | 0.47 | 0.040 | 0.54 | 0.013 |
| supervised (labels) | 0.48 | 0.199 | 0.46 | 0.114 |
| joint cross-modal training | 0.96 | 0.984 | 0.90 | 0.879 |

- Independent JEPA training beats random frozen and wrong-pair controls (ID R@1: +0.217 vs random, paired p=1e-5; +0.253 vs shuffled). This supports a weak form of **H1** on in-distribution layouts.
- It does **not** match joint training, and OOD alignment is weak with frequent partial collapse.
- Alignment survives INT8 and INT4 simulated quantisation (OOD R@1 0.040→0.033), and fails at INT2 (0.007): weak support for **H4**, simulated only.
- **H3 (frozen-policy transfer) is unresolved.** v1 had no policy headroom. In v2 the headroom exists (oracle CNN policy 0.67 / 0.89), the supervised positive control aligns near-perfectly, yet transferred policy success (0.29 OOD) stays below the random walk (0.45) and well below native (0.54). Spatial JEPA latents lose the sparse agent/resource/hazard cells entirely.
## Spatial v3: rare-cell-preserving objectives (3 seeds; `SPATIAL_V3_RESULTS.md`)
Two findings came out of exploratory single-seed runs on the **calibration** pool (test pools untouched):
- **Positional shortcut.** 99.9% of the v2 spatial-JEPA latent variance was a pure grid-position code (random encoder: 38%). Positives are matched cell by cell, so a position code is perfectly view-invariant and solves the objective without encoding the world. All v2 spatial-JEPA results are therefore uninformative about JEPA (see NEGATIVE_RESULTS). Fix: remove the per-position batch mean before whitening (`*_pc`).
- **Invariance ranks rare cells last.** Even position-centred (and at C=32), JEPA keeps spatially correlated structure (wall regions survive single-cell occlusion) and drops isolated agent/resource cells; balanced cell recall stays below a *random* encoder's. Label-free input-rarity weighting plus a per-cell reconstruction term recovered them; a rotation could not align them across modalities, but a rarity-weighted linear map could.

Results on held-out layouts, frozen policy trained on symbolic encoder A only, transferred to vision encoder B through an 80-parameter rarity-weighted linear adapter (`ridge_w`) fit on 400 calibration states:

| condition | split | native (A) | policy retrained on B | transfer ridge_w | shuffled-calib | random map | random walk |
|---|---|---|---|---|---|---|---|
| supervised | ID | 0.72 | 0.71 | 0.49 | 0.08 | 0.11 | 0.35 |
| JEPA pc + rarity + recon | ID | 0.74 | 0.48 | 0.14 | 0.08 | 0.10 | 0.35 |
| **reconstruction only (ae_irw)** | ID | 0.78 | 0.83 | **0.64** | 0.10 | 0.16 | 0.35 |
| supervised | OOD maze | 0.53 | 0.49 | 0.32 | 0.13 | 0.26 | 0.45 |
| JEPA pc + rarity + recon | OOD maze | 0.54 | 0.40 | 0.23 | 0.18 | 0.17 | 0.45 |
| **reconstruction only (ae_irw)** | OOD maze | 0.60 | 0.63 | **0.51** | 0.22 | 0.24 | 0.45 |
| JEPA good / good_pc | both | 0.15 | 0.15–0.17 | 0.15–0.16 | — | — | — |

- **First frozen-policy transfer that beats its controls, ID only:** ae_irw transfer 0.64 vs random walk 0.35 (paired p=0.002, n=3), vs shuffled-calibration 0.10 and random map 0.16; retention 0.64/0.78 = 82%, with an 80-parameter adapter vs retraining a ~440k-parameter policy head. On held-out mazes it beats its adapter controls (vs shuffled-calibration +0.29, p=0.04) but **not** the random walk (0.51 vs 0.45, p=0.38).
- **It is not a JEPA result.** Adding the JEPA term to the same reconstruction objective made transfer worse (ID 0.14 vs 0.64, p=4e-4) and hurt the vision encoder's own usefulness (0.48 vs 0.83). Pure JEPA variants stay at a constant-action policy (0.15).
- Encoders here are still trained **independently** (no cross-modal signal); the result supports a weak H3 for independently trained reconstruction encoders on familiar layout families.

- Cross-architecture (3 seeds): all three symbolic encoders reach OOD CKA 0.74–0.82 against the CNN; retrieval differences are within noise.

## Hypothesis status
H1 weakly supported (ID only) · H2 inconclusive · H3 **weakly supported in-distribution for reconstruction encoders only** (not for JEPA; not OOD) · H4 weak, simulated · H5–H7 not implemented.

## Next steps (ordered, see `research/NEXT_EXPERIMENTS.md`)
1. Confirm the ae_irw transfer with 5 seeds and a pre-stated analysis (ID transfer vs random walk and vs shuffled-calibration).
2. Close the OOD gap: transfer on mazes does not beat the random walk; the native policy itself is weak there (0.60 vs oracle 0.67).
3. Find a JEPA positive-pair design that keeps isolated cells (e.g. block occlusion, counterfactual one-cell changes) and test it against ae_irw.
4. Only then: language/graph modalities, plasticity repair, SLIP, real packed inference.

## Reproduce
```
pip install -r requirements.txt
set PYTHONPATH=src
python -m pytest tests
python -m sonapse_convergence 12 --config pilot --seeds 5     # ~8 min/seed, 8 CPU threads
python -m sonapse_convergence 3  --config pilot --seeds 3
python scripts/run_spatial.py                                  # v2 spatial campaign, ~25 min/seed
python scripts/run_spatial_v3.py pilot 3                       # v3 spatial campaign, ~50 min/seed
python scripts/make_reports.py pilot                           # tables + dashboard/results.js
```
