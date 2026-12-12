"""Pre-registered confirmation run (research/PREREG_V3_CONFIRM.md). Resumable per seed."""
import sys
sys.path.insert(0, "src")
from sonapse_convergence.spatial import run_spatial_seed
for s in (10, 11, 12, 13, 14):
    run_spatial_seed(s, "pilot", conditions=["ae_irw"], out_dir="experiments/results/spatial_confirm_v3")
