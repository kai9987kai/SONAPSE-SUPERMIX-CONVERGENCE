# Hypotheses and current status

Status is limited to what was actually run (CPU pilot, see `reports/`). "Untested" means no code ran for it.

| ID | Hypothesis | Status |
|---|---|---|
| H1 | Independently trained encoders on different modalities learn compatible latents | **Weakly supported, ID layouts only** (R@1 0.257 vs 0.040 random, 0.004 shuffled; OOD 0.039; joint training far stronger) |
| H2 | Cross-architecture compatibility | **Inconclusive** (3 seeds; OOD CKA 0.74–0.82, retrieval differences within noise) |
| H3 | Frozen policy transfers through a small adapter | **Weakly supported, ID only, reconstruction encoders only** (v3, 3 seeds): 0.64 transfer vs 0.78 native, random walk 0.35 (p=0.002), shuffled-calib 0.10, 80-param adapter. OOD mazes: 0.51 vs random walk 0.45, n.s. JEPA encoders: not demonstrated |
| H4 | Alignment survives quantisation | **Weak, simulated only**: OOD R@1 0.040→0.033 at INT4, 0.007 at INT2 |
| H5 | Local plasticity improves alignment | **Untested (not implemented)** |
| H6 | Multimodal semantic transfer (language, graph, temporal) | **Untested** — only symbolic + rendered vision exist |
| H7 | Compositional specialists via shared interface | **Untested** |

Exploratory vs confirmatory: everything here is **exploratory**. No hypothesis was pre-registered with a locked
analysis before data were seen; the positive-pair design, the whitening objective (twice: ridge bug, positional shortcut) and the spatial objectives (v3 variants chosen on seed-0 calibration diagnostics) were changed after seeing data (originals kept in
`experiments/results/pilot_v1_failed/` and `*_buggy_whitening/`).
