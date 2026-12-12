import argparse
import time

from . import experiments as E


def main():
    ap = argparse.ArgumentParser(prog="sonapse_convergence")
    ap.add_argument("phase", choices=["12", "3", "spatial"], help="12 = convergence+controls+compression, 3 = cross-architecture")
    ap.add_argument("--config", default="smoke", choices=list(E.CONFIGS))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--arch", default="mlp")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for s in range(a.seeds):
        t = time.time()
        if a.phase == "12":
            E.run_phase12(s, a.config, a.arch, force=a.force)
        elif a.phase == "spatial":
            from .spatial import run_spatial_seed
            run_spatial_seed(s, a.config, force=a.force)
        else:
            E.run_arch_matrix(s, a.config, force=a.force)
        print(f"phase {a.phase} {a.config} seed {s} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
