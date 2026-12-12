"""Aggregate measured JSON results -> markdown tables + dashboard/results.js. No numbers are typed by hand."""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sonapse_convergence.utils import paired, summarize  # noqa: E402

cfg = sys.argv[1] if len(sys.argv) > 1 else "pilot"
R = ROOT / "experiments" / "results"
p12 = [json.load(open(f)) for f in sorted(glob.glob(str(R / cfg / "phase12_mlp_seed*.json")))]
p3 = [json.load(open(f)) for f in sorted(glob.glob(str(R / cfg / "phase3_seed*.json")))]
fmt = lambda s: f"{s['mean']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}]"
CONDS = list(p12[0]["conditions"]) if p12 else []
out = {"config": cfg, "n_seeds_phase12": len(p12), "n_seeds_phase3": len(p3)}


def col(split, cond, metric):
    return [r["conditions"][cond][split][metric] for r in p12]


def table(split, metrics, title):
    lines = [f"### {title} ({split}; mean [95% CI] over {len(p12)} seeds)", "",
             "| condition | " + " | ".join(m for m, _ in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for c in CONDS:
        lines.append(f"| {c} | " + " | ".join(fmt(summarize(col(split, c, m))) for m, _ in metrics) + " |")
    return "\n".join(lines) + "\n"


md_align, md_transfer, md_base = [], [], []
for split in ("test_ood", "test_id"):
    md_align.append(table(split, [("cka", 0), ("procrustes_rel_err", 0), ("procrustes_R@1", 0), ("procrustes_R@5", 0),
                                  ("shuffled_calib_R@1", 0), ("cca_mean", 0), ("eff_rank_A", 0), ("eff_rank_B", 0)],
                          "Alignment"))
    md_transfer.append(table(split, [("native_success", 0), ("transfer_success", 0), ("shuffled_calib_transfer_success", 0),
                                     ("random_map_transfer_success", 0), ("retention", 0)], "Frozen-policy transfer"))
if p12:
    ref = {s: {k: summarize([r["reference"][s][k] for r in p12]) for k in p12[0]["reference"][s]} for s in ("test_ood", "test_id")}
    md_base.append("### Reference policies (success rate)\n\n| split | " + " | ".join(ref["test_ood"]) + " |\n|---|" + "---|" * len(ref["test_ood"]))
    for s in ref:
        md_base.append(f"| {s} | " + " | ".join(fmt(v) for v in ref[s].values()) + " |")
    out["reference"] = ref

    cmp_rows = []
    for split in ("test_ood", "test_id"):
        for a, b in (("good", "random"), ("good", "shuffled"), ("temporal", "random"), ("good", "noise_aug"),
                     ("good", "shift_aug"), ("good", "joint"), ("supervised", "random")):
            if a in CONDS and b in CONDS:
                for m in ("cka", "procrustes_R@1", "transfer_success"):
                    q = paired(col(split, a, m), col(split, b, m))
                    cmp_rows.append(f"| {split} | {a} − {b} | {m} | {q['mean_diff']:+.3f} | {q['d_z']:.2f} | {q['p']:.3g} |")
    md_align.append("### Paired comparisons across seeds (exploratory; no multiple-comparison correction)\n\n"
                    "| split | contrast | metric | mean diff | d_z | p (paired t) |\n|---|---|---|---|---|---|\n" + "\n".join(cmp_rows) + "\n")
    out["conditions"] = {c: {s: {m: summarize(col(s, c, m)) for m in p12[0]["conditions"][c][s]
                                 if isinstance(p12[0]["conditions"][c][s][m], (int, float))}
                             for s in ("test_ood", "test_id")} for c in CONDS}
    out["params"] = {c: {k: p12[0]["conditions"][c][k] for k in ("params_A", "params_B", "adapter_params")} for c in CONDS}
    comp = {}
    for bits in ("32", "8", "4", "2"):
        comp[bits] = {k: summarize([r["compression"][bits][k] for r in p12 if "compression" in r]) for k in
                      ("R1", "cka", "transfer_success", "package_bytes_vision_path", "encoder_B_bytes")}
    out["compression"] = comp
    md_c = ["| bits | R@1 | CKA | transfer success | encoder-B bytes | package bytes (B + adapter + policy) |", "|---|---|---|---|---|---|"]
    for b, v in comp.items():
        md_c.append(f"| INT{b}" if b != "32" else "| FP32")
        md_c[-1] += f" | {fmt(v['R1'])} | {fmt(v['cka'])} | {fmt(v['transfer_success'])} | {v['encoder_B_bytes']['mean']:.0f} | {v['package_bytes_vision_path']['mean']:.0f} |"
    out["latent_sample"] = p12[0].get("latent_sample")
if p3:
    rows = ["| symbolic arch | params | CKA(ood) | Procrustes R@1(ood) | native success(ood) | transfer success(ood) |", "|---|---|---|---|---|---|"]
    out["arch"] = {}
    for a in ("mlp", "gru", "sparse"):
        g = lambda m: summarize([r["archs"][a]["test_ood"][m] for r in p3])
        out["arch"][a] = {m: g(m) for m in ("cka", "procrustes_R@1", "native_success", "transfer_success")}
        rows.append(f"| {a} | {p3[0]['archs'][a]['params_A']} | " + " | ".join(fmt(g(m)) for m in ("cka", "procrustes_R@1", "native_success", "transfer_success")) + " |")
    ss = ["", "Symbolic-vs-symbolic (different architectures, OOD maze):", "", "| pair | CKA | Procrustes R@1 |", "|---|---|---|"]
    for k in p3[0]["sym_sym_cka"]:
        ss.append(f"| {k} | " + fmt(summarize([r["sym_sym_cka"][k]["cka"] for r in p3])) + " | " + fmt(summarize([r["sym_sym_cka"][k]["R1"] for r in p3])) + " |")
    md_transfer.append(f"### Cross-architecture (Phase 3, {len(p3)} seeds)\n\n" + "\n".join(rows + ss) + "\n")

diag = []
for d in ("pilot_v1_failed", "pilot_diag_buggy_whitening", "pilot_long_diag_buggy_whitening", "pilot_fixedwhiten_diag"):
    for f in sorted(glob.glob(str(R / d / "*.json"))):
        j = json.load(open(f))
        for c, v in j["conditions"].items():
            o = v["test_ood"]
            diag.append(f"| {d} | {c} | {o['cka']:.3f} | {o['procrustes_R@1']:.3f} | {o['native_success']:.3f} | {o['transfer_success']:.3f} |")
out["diagnostics"] = diag

sp = [json.load(open(f)) for f in sorted(glob.glob(str(R / "spatial_pilot" / "spatial_seed*.json")))]
md_sp = []
if sp:
    out["spatial"] = {"n_seeds": len(sp), "reference": {s_: {k: summarize([j["reference"][s_][k] for j in sp]) for k in sp[0]["reference"][s_]} for s_ in ("test_ood", "test_id")}, "conditions": {}}
    keys = ["cka_aligned", "procrustes_R@1", "probe_A_on_B_aligned", "probe_A_on_B_shuffled_calib", "probe_A_on_B_random_map", "probe_majority_baseline",
            "native_success", "transfer_success", "shuffled_calib_transfer_success", "random_map_transfer_success", "eff_rank_A", "eff_rank_B"]
    for s_ in ("test_ood", "test_id"):
        md_sp.append(f"### Reference policies ({s_}, {len(sp)} seeds)\n\n| " + " | ".join(out["spatial"]["reference"][s_]) + " |\n|" + "---|" * len(out["spatial"]["reference"][s_]) + "\n| " + " | ".join(fmt(v) for v in out["spatial"]["reference"][s_].values()) + " |\n")
        md_sp.append(f"### Spatial-latent results ({s_})\n\n| condition | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys))
        for c in sp[0]["conditions"]:
            vals = {k: summarize([j["conditions"][c][s_][k] for j in sp]) for k in keys}
            out["spatial"]["conditions"].setdefault(c, {})[s_] = vals
            md_sp.append(f"| {c} | " + " | ".join(fmt(vals[k]) for k in keys) + " |")
        md_sp.append("")
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "SPATIAL_RESULTS.md").write_text("<!-- AUTO-GENERATED -->\n# Spatial-latent (v2) results, measured\n\n" + "\n".join(md_sp) + "\n", encoding="utf-8")

sp3 = [json.load(open(f)) for f in sorted(glob.glob(str(R / "spatial_pilot_v3" / "spatial_seed*.json")))]
md3 = []
if sp3:
    C3 = list(sp3[0]["conditions"])
    g3 = lambda c, s_, k, sub=None: [(j["conditions"][c][s_][k][sub] if sub else j["conditions"][c][s_][k]) for j in sp3]
    out["spatial_v3"] = {"n_seeds": len(sp3), "conditions": {}, "reference": {s_: {k: summarize([j["reference"][s_][k] for j in sp3]) for k in sp3[0]["reference"][s_]} for s_ in ("test_ood", "test_id")}}
    rec_keys = ["recall_A_native", "recall_B_native", "recall_A_on_B_aligned", "recall_A_on_B_procrustes_w", "recall_A_on_B_ridge_w",
                "recall_A_on_B_ridge_w_shuffled_calib", "recall_A_on_B_random_map"]
    pol_keys = ["native_success", "vision_native_success", "transfer_success", "transfer_success_procrustes_w", "transfer_success_ridge_w",
                "transfer_success_ridge_w_shuffled_calib", "random_map_transfer_success", "procrustes_R@1"]
    for s_ in ("test_ood", "test_id"):
        ref = out["spatial_v3"]["reference"][s_]
        md3.append(f"## {s_} ({len(sp3)} seeds, mean [95% CI])\n\nReference policies: " + ", ".join(f"{k} {fmt(v)}" for k, v in ref.items()) + "\n")
        md3.append("### Balanced cell-class recall (class-balanced linear probe fitted on calibration latents of A, or of B for `recall_B_native`)\n\n| condition | " + " | ".join(k.replace("recall_", "") for k in rec_keys) + " |\n|---|" + "---|" * len(rec_keys))
        for c in C3:
            vals = {k: summarize(g3(c, s_, k, "balanced")) for k in rec_keys}
            out["spatial_v3"]["conditions"].setdefault(c, {}).setdefault(s_, {}).update({k + "_balanced": v for k, v in vals.items()})
            md3.append(f"| {c} | " + " | ".join(fmt(vals[k]) for k in rec_keys) + " |")
        md3.append("\n### Per-class recall, A's probe on aligned B (ridge_w adapter)\n\n| condition | floor | wall | resource | hazard | agent |\n|---|---|---|---|---|---|")
        for c in C3:
            md3.append(f"| {c} | " + " | ".join(fmt(summarize(g3(c, s_, "recall_A_on_B_ridge_w", n))) for n in ("floor", "wall", "resource", "hazard", "agent")) + " |")
        md3.append("\n### Frozen-policy transfer (policy trained on A's latents only; success rate)\n\n| condition | " + " | ".join(pol_keys) + " |\n|---|" + "---|" * len(pol_keys))
        for c in C3:
            vals = {k: summarize(g3(c, s_, k)) for k in pol_keys}
            out["spatial_v3"]["conditions"][c][s_].update(vals)
            md3.append(f"| {c} | " + " | ".join(fmt(vals[k]) for k in pol_keys) + " |")
        cmp3 = []
        for a, b, m in (("good_pc_irw_rec", "good", "recall_A_on_B_ridge_w"), ("good_pc_irw_rec", "ae_irw", "recall_A_on_B_ridge_w"),
                        ("good_pc_irw_rec", "random", "recall_A_on_B_ridge_w"), ("good_pc_irw_rec", "ae_irw", "transfer_success_ridge_w"),
                        ("good_pc_irw_rec", "random", "transfer_success_ridge_w"), ("good_pc_irw_rec", "good", "transfer_success_ridge_w")):
            if a in C3 and b in C3:
                xa = g3(a, s_, m, "balanced") if m.startswith("recall") else g3(a, s_, m)
                xb = g3(b, s_, m, "balanced") if m.startswith("recall") else g3(b, s_, m)
                q = paired(xa, xb)
                cmp3.append(f"| {a} − {b} | {m} | {q['mean_diff']:+.3f} | {q['d_z']:.2f} | {q['p']:.3g} |")
        for c in C3:
            q = paired(g3(c, s_, "transfer_success_ridge_w"), g3(c, s_, "transfer_success_ridge_w_shuffled_calib"))
            cmp3.append(f"| {c}: ridge_w − shuffled-calib ridge_w | transfer_success | {q['mean_diff']:+.3f} | {q['d_z']:.2f} | {q['p']:.3g} |")
        md3.append("\n### Paired comparisons (exploratory, n=3 seeds, no correction)\n\n| contrast | metric | mean diff | d_z | p |\n|---|---|---|---|---|\n" + "\n".join(cmp3) + "\n")
(ROOT / "reports" / "SPATIAL_V3_RESULTS.md").write_text(
    "<!-- AUTO-GENERATED by scripts/make_reports.py from experiments/results/spatial_pilot_v3 -->\n# Spatial v3: rare-cell-preserving objectives (measured)\n\n"
    "Conditions: see `SP_CONDITIONS` comments in `src/sonapse_convergence/spatial.py`. `_w` adapters are fitted with label-free "
    "input-rarity weights from the calibration observations.\n\n" + "\n".join(md3) + "\n", encoding="utf-8")

hdr = f"<!-- AUTO-GENERATED by scripts/make_reports.py from experiments/results/{cfg}; do not edit by hand -->\n\n"
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "BASELINE_RESULTS.md").write_text(hdr + "# Baseline results (measured)\n\n" + "\n".join(md_base) + "\n", encoding="utf-8")
(ROOT / "reports" / "ALIGNMENT_RESULTS.md").write_text(hdr + "# Alignment results (measured)\n\n" + "\n".join(md_align), encoding="utf-8")
(ROOT / "reports" / "TRANSFER_RESULTS.md").write_text(hdr + "# Transfer results (measured)\n\n" + "\n".join(md_transfer), encoding="utf-8")
(ROOT / "reports" / "COMPRESSION_RESULTS.md").write_text(hdr + "# Compression results (measured; simulated quantisation, no packed runtime)\n\n" + "\n".join(md_c if p12 else []) + "\n", encoding="utf-8")
(ROOT / "reports" / "DIAGNOSTIC_RUNS.md").write_text(hdr + "# Single-seed diagnostic runs (seed 0, OOD maze)\n\n| run | condition | CKA | R@1 | native | transfer |\n|---|---|---|---|---|---|\n" + "\n".join(diag) + "\n", encoding="utf-8")
(ROOT / "dashboard").mkdir(exist_ok=True)
(ROOT / "dashboard" / "results.js").write_text("const RESULTS = " + json.dumps(out) + ";\n", encoding="utf-8")
print("wrote reports for", len(p12), "phase12 seeds,", len(p3), "phase3 seeds")
