# Prioritised next experiments (by expected information per CPU-hour)

Updated after the v3 spatial campaign (`reports/SPATIAL_V3_RESULTS.md`).

1. **Confirm the in-distribution transfer result.** ae_irw (independent rarity-weighted reconstruction encoders) + rarity-weighted linear adapter, 5 fresh seeds (not seed 0), analysis stated in advance: transfer vs random walk and vs shuffled-calibration adapter, ID split. ~4 CPU-hours.
2. **Close the OOD (maze) gap.** Native success on mazes is 0.60 vs oracle 0.67, and transfer (0.51) does not beat the random walk (0.45). Try training the policy with maze-like layouts excluded but more layout diversity, or longer BC; report whether the gap is in the policy or in the adapter.
3. **Calibration efficiency curve.** Transfer vs number of calibration states (25/50/100/200/400) and vs retraining a policy head on B with the same number of labelled states. This is the "fewer samples than retraining" success criterion.
4. **A JEPA view design that keeps isolated cells.** Random single-cell occlusion makes rare cells the least invariant features. Test block occlusion and counterfactual one-cell changes as positives; compare against ae_irw with matched compute.
5. **Policy-loss fine-tuned adapter** as an upper-bound diagnostic for how much of the native-to-transfer gap is adapter capacity.
6. **Cross-architecture on the spatial design** (GRU/sparse symbolic encoders), only after (1) holds.
7. Only then: language/graph modalities, compression of the working pipeline with real packed inference, plasticity repair, SLIP.

Dropped: training-length sweep of vector JEPA (superseded by the spatial design); known-spectrum toy world (still useful for validating the objective, lower priority now that the failure mode is identified).
