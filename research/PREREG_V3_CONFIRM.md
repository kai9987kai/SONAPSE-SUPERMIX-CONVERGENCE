# Pre-registered confirmation: frozen-policy transfer with rarity-weighted reconstruction encoders

Written before any confirmation data were generated (2026-12-12). Code frozen at this commit-less state; the
SHA-256 of `src/sonapse_convergence/spatial.py` at launch is recorded in `experiments/results/spatial_confirm_v3/LAUNCH.txt`.

**Condition:** `ae_irw` (independent symbolic and vision encoders, label-free rarity-weighted per-cell reconstruction,
no cross-modal signal), config `pilot`, C=8. Frozen CNN policy trained on symbolic latents only.
**Adapter:** `ridge_w` (80 parameters), fitted on the 400-state calibration pool with label-free input-rarity weights.
**Seeds:** 10, 11, 12, 13, 14 (fresh; seeds 0-2 were used for selection and are excluded).

**Primary outcome:** in-distribution (`test_id`, 150 episodes) success of the transferred policy, `transfer_success_ridge_w`.

**Primary tests** (paired across the 5 seeds, two-sided paired t-test, Holm correction over the two tests, alpha 0.05):
1. `transfer_success_ridge_w` > random-walk reference (`reference.test_id.random_policy`).
2. `transfer_success_ridge_w` > `transfer_success_ridge_w_shuffled_calib`.

H3 (in-distribution, reconstruction encoders) is called **confirmed** only if both tests are significant in the stated
direction. Otherwise it is reported as **not confirmed**, with the numbers.

**Secondary (descriptive, no claims):** retention = transfer / native; the same two contrasts on `test_ood`;
random-map adapter; balanced recall of A's probe on aligned B.

No changes to code, config, seeds, metrics or analysis after launch. Any deviation will be listed here.
