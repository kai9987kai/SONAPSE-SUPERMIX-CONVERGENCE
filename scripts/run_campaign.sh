#!/usr/bin/env bash
# Pilot campaign (CPU, resumable: finished (config, seed) JSONs are skipped).
# The single-seed diagnostics in experiments/results/{pilot_diag,pilot_long_diag} were run separately
# via sonapse_convergence.experiments.run_phase12(..., conditions=[...], out_dir=...) with configs pilot / pilot_long.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m sonapse_convergence 12 --config pilot --seeds 5
python -m sonapse_convergence 3 --config pilot --seeds 3
python scripts/make_reports.py pilot
