"""v3 spatial campaign: position-centred / rarity-weighted / reconstruction objectives, weighted adapters,
autoencoder control. Writes experiments/results/spatial_pilot_v3/. Resumable per seed."""
import sys
sys.path.insert(0, "src")
from sonapse_convergence.spatial import run_spatial_seed
CONDS = ["supervised", "random", "good", "good_pc", "good_pc_irw_rec", "ae_irw"]
cfg = sys.argv[1] if len(sys.argv) > 1 else "pilot"
for s in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3):
    run_spatial_seed(s, cfg, conditions=CONDS, out_dir=f"experiments/results/spatial_{cfg}_v3")
