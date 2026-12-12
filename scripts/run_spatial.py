"""v2 spatial-latent campaign (supervised positive control, JEPA good views, random frozen). Resumable."""
import sys
sys.path.insert(0, "src")
from sonapse_convergence.spatial import run_spatial_seed
for s in range(3):
    run_spatial_seed(s, "pilot", conditions=["supervised", "good", "random"])
