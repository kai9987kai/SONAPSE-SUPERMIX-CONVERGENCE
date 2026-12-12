# Research evidence register (Phase 0)

Method: pages were fetched on 2026-12-11 and summarised by a fetch agent. **Nothing here was cloned,
executed or independently validated.** Metrics quoted from READMEs are the repositories' own claims.
No code, weights or datasets from any of these projects are imported into this repository (provenance: none).

## Primary paper
| Item | Status | Notes |
|---|---|---|
| arXiv 2610.39302 "Proving and Improving the Platonic Representation Hypothesis with JEPAs" (Balestriero, LeCun; v1, 29 Oct 2026) | Exists. HTML was truncated; the final ~115k characters (appendices) were **not read**. Experimental details below rest partly on a model summary. | Claim: JEPAs trained separately per modality converge up to one rotation when positives are two observations of the same world state ("good views"); next-token prediction = JEPA with "bad views". |
| Prop. 1 (as reported) | Objective form: squared distance between embeddings, embeddings whitened (zero mean, identity covariance); minimisers are rotations of a spectral embedding. | Needs a spectral gap, injective renderings, shared positive-pair distribution, identity predictor. |
| Paper's own stated limits | Population-level theory; real modalities lossy; experiments only partly satisfy hypotheses; image views mostly crops. | |
| https://github.com/galilai-group/prh-proof | Exists (MIT; Linux, CUDA for training). **Not run here.** | |

## Existing kai9987kai repositories
| Repository | Verified? | Observed (README/file listing only) |
|---|---|---|
| SONAPSE-central | Exists | Connectome / plasticity research index; no checkpoints or metrics named |
| SUPERMIX-central | Exists | MoE routing, grafting, distillation; CPU-first |
| SONAPSE-PLATONIC | Exists | Procrustes-style alignment pilot on synthetic 16-d tasks; README reports ridge 92.2%, Procrustes 90.5%, random map 26.3% and says results are **not confirmatory** |
| SONAPSE-PICO | Exists | `.pico` packed recurrent agents (exports/pico-{1,3,5}) |
| SONAPSE-PICO2 | Exists | C engine + browser demo; `models/pilot-7-64-aux1.pico2` |
| SONAPSE-PICO-ASCENT | Exists | C99 runtime, locked layout splits, student/finalist models, HF links |
| SONAPSE-MICROLEX | Exists | Byte-efficient LM packages (124,010 and 143,028 bytes); exploratory |
| SONAPSE-RECURSION | Exists | Neural state-maintenance lab; results/ JSON |
| supermix-dataproject | Exists | 268,202 rows / 38 configs (README); fixtures "too small for performance claims" |
| **SONAPSE-NEXUS** | **NOT VERIFIED — HTTP 404** | Listed in the brief; could not be found |
| huggingface.co/kai9987kai | Not inspected in this run | |

## Reuse decision
Because the C99 runtimes in PICO2/ASCENT were not built or run here (no C compiler on this machine) and no
checkpoint format was validated, Phase 8 (portable deployment / Python-C99 parity) is **not done**.
