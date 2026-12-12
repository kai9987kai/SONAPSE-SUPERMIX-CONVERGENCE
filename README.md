# SONAPSE-SUPERMIX-CONVERGENCE

Experimental harness for testing whether independently trained encoders converge to alignable latents, so a frozen capability head can be reused through a small adapter.

**Honest status:** a working, tested pilot harness. Independent JEPA encoders align measurably on in-distribution layouts (R@1 0.26 vs chance 0.003), weakly out-of-distribution; frozen-policy transfer works in-distribution only for independently trained *reconstruction* encoders (0.64 vs 0.35 random walk, 3 seeds), not for JEPA and not on held-out mazes. Two earlier JEPA findings were artefacts (a whitening bug and a positional shortcut) and are retracted (see NEGATIVE_RESULTS). See [reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md), [reports/NEGATIVE_RESULTS.md](reports/NEGATIVE_RESULTS.md) and [reports/LIMITATIONS.md](reports/LIMITATIONS.md).

- `src/sonapse_convergence/` — environments, observations/positive pairs, encoders (MLP, GRU, sparse-recurrent, CNN), JEPA, alignment, metrics, policy, compression, experiments
- `tests/` — 17 tests · `scripts/` — campaign and report generation · `dashboard/index.html` — viewer for measured results
- `experiments/results/` — raw JSON per seed, incl. preserved failed runs · `manifests/` — evidence register, checksums
- `research/` — hypotheses, related work, novelty, next experiments

Not implemented: language/graph modalities, plasticity, SLIP, routing, evolutionary selection, C99 runtime/parity, human-in-the-loop UI. Existing SONAPSE/SUPERMIX repos were only inspected (no code reused); `SONAPSE-NEXUS` returned 404. See `manifests/EVIDENCE_REGISTER.md`.

Quick start: `pip install -r requirements.txt`, then `set PYTHONPATH=src` and `python -m sonapse_convergence 12 --config smoke` (≈30 s).
