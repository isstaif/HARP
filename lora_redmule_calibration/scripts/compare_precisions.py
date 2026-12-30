"""FP16 vs FP32 on RedMulE: the cross-mode comparison (README.md, "FP16 vs FP32").

Inputs (both produced by the per-mode analyses):
  data/results_sample.csv       FP32 measurements and Deeploy FP32 tile counts (README_FP32.md)
  data/results_fp16_sample.csv  FP16 measurements and Deeploy FP16 tile counts (README_FP16.md)
  data/memory_compare.csv       Deeploy FP32 tile counts from code generation, for points without an FP32 simulation
  data/calibration.json, data/calibration_fp16.json
Outputs:
  data/fp16_vs_fp32.csv          per point: FP16 and FP32 totals, FP16 / FP32, tile counts for A in both
  data/fp16_vs_fp32_summary.json ratio statistics, rank slopes and per-element offsets per shape, both calibrations
  data/fig_fp16_vs_fp32.pdf/png  rank sweeps (FP16 vs FP32 measured) and FP16 / FP32 against the FP32 tile count

Usage (HARP's environment, from this folder): python scripts/compare_precisions.py
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
SWEEP_SHAPES = {(128, 128, 128): "MobileBERT Q/K/O", (64, 128, 128): "CCT2/4", (256, 256, 256): "CCT6/7"}


def load():
    fp32 = {r["model"]: r for r in csv.DictReader(open(os.path.join(DATA, "results_sample.csv")))}
    mem = {r["model"]: r for r in csv.DictReader(open(os.path.join(DATA, "memory_compare.csv")))}
    rows = []
    for r in csv.DictReader(open(os.path.join(DATA, "results_fp16_sample.csv"))):
        p = r["point"]
        f = fp32.get(p, {})
        ok32 = f.get("status") == "pass"
        t32 = f.get("tiles_A") or mem.get(p, {}).get("deeploy_tiles_A", "")
        rows.append({
            "point": p, "M": int(r["M"]), "d_in": int(r["d_in"]), "d_out": int(r["d_out"]), "rank": int(r["rank"]),
            "fp16_total": int(r["deeploy_total"]),
            "fp32_total": int(f["deeploy_total"]) if ok32 else "",
            "fp32_status": f.get("status", "not run"),
            "fp16_over_fp32": round(int(r["deeploy_total"]) / int(f["deeploy_total"]), 4) if ok32 else "",
            "tiles_A_fp16": int(r["tiles_A"]), "tiles_A_fp32": int(t32) if t32 else "",
            "tiles_A_fp32_source": "simulation" if f.get("tiles_A") else ("code generation" if t32 else ""),
        })
    return rows


def summarize(rows):
    both = [r for r in rows if r["fp32_total"] != ""]
    ratio = np.array([r["fp16_over_fp32"] for r in both])
    shapes = {}
    for shape, label in SWEEP_SHAPES.items():
        q = sorted((r for r in both if (r["M"], r["d_in"], r["d_out"]) == shape), key=lambda r: r["rank"])
        rk = np.array([r["rank"] for r in q])
        io = shape[0] * (shape[1] + 2 * shape[2])
        fits = {}
        for prec in ("fp16", "fp32"):
            b, a = np.polyfit(rk, [r[f"{prec}_total"] for r in q], 1)
            fits[prec] = {"intercept_cycles": float(a), "slope_cycles_per_rank": float(b)}
        shapes[label] = {"shape": list(shape), "io_elements": io, **fits,
                         "ratio_range": [float(min(r["fp16_over_fp32"] for r in q)),
                                         float(max(r["fp16_over_fp32"] for r in q))]}
    cal32 = json.load(open(os.path.join(DATA, "calibration.json")))
    cal16 = json.load(open(os.path.join(DATA, "calibration_fp16.json")))
    narrow = np.array([r["fp16_over_fp32"] for r in both if r["d_in"] < 1000])
    s = {
        "points_with_both": len(both), "points_fp16_only": len(rows) - len(both),
        "fp16_over_fp32_median": float(np.median(ratio)), "fp16_over_fp32_min": float(ratio.min()),
        "fp16_over_fp32_max": float(ratio.max()),
        "fp16_over_fp32_narrow_min": float(narrow.min()), "fp16_over_fp32_narrow_max": float(narrow.max()),
        "rank_sweeps": shapes,
        # like for like: the FP16 fit in the FP32 form (calibration_fp16.json "previous_form"); the refined FP16
        # form also charges the LoRA weights to beta and has an input-reload term, so its alpha is not comparable
        "calibration_same_form": {k: {"alpha": c["alpha"], "beta": c["beta"], "gamma": c["gamma"]}
                                  for k, c in (("fp32", cal32), ("fp16", cal16.get("previous_form", cal16)))},
        "calibration_fp16_refined": {k: cal16[k] for k in ("alpha", "beta", "gamma", "gamma_x") if k in cal16},
        "alpha_fp32_over_fp16": cal32["alpha"] / cal16.get("previous_form", cal16)["alpha"],
        "beta_fp16_over_fp32": cal16.get("previous_form", cal16)["beta"] / cal32["beta"],
    }
    return s


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots 1 and 4 of the reference palette (the series colours used in the per-mode figures)
    C16, C32 = "#257de0", "#f2a600"
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "axes.linewidth": 0.6, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    for i, ((shape, label), ax) in enumerate(zip(SWEEP_SHAPES.items(), axes[:3])):
        q = sorted((r for r in rows if (r["M"], r["d_in"], r["d_out"]) == shape), key=lambda r: r["rank"])
        rk = [r["rank"] for r in q]
        d16 = np.array([r["fp16_total"] for r in q]) / 1e3
        d32 = np.array([r["fp32_total"] for r in q]) / 1e3
        ax.plot(rk, d32, color=C32, lw=2, marker="D", ms=4, mec="white", mew=0.8, label="FP32 (measured)")
        ax.plot(rk, d16, color=C16, lw=2, marker="o", ms=4.5, mec="white", mew=1, label="FP16 (measured)")
        ax.text(0.04, 0.96, f"FP16 ÷ FP32\n{np.min(d16 / d32):.2f}–{np.max(d16 / d32):.2f}", transform=ax.transAxes,
                va="top", fontsize=6.3, color=TEXT)
        ax.set_title(f"({'abc'[i]}) {label}\n{shape[0]}×{shape[1]}→{shape[2]}", loc="left", fontsize=7.5, color=TEXT)
        ax.set_xticks([2, 16, 32, 64])
        ax.set_xlim(0, 68)
        ax.set_ylim(0, d32.max() * 1.3)
        ax.set_xlabel("LoRA rank r")
        if i == 0:
            ax.set_ylabel("Latency (k cycles)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    ax = axes[3]
    both = [r for r in rows if r["fp32_total"] != ""]
    ax.scatter([r["tiles_A_fp32"] for r in both], [r["fp16_over_fp32"] for r in both], s=16, color=C16,
               edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(0.5, color=TEXT2, lw=0.6, ls=(0, (3, 2)))
    ax.text(1.05, 0.52, "half the bytes", fontsize=6, color=TEXT2)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("L1 tiles for A (FP32)")
    ax.set_ylabel("FP16 ÷ FP32 latency")
    ax.set_title(f"(d) {len(both)} points with both", loc="left", fontsize=7.5, color=TEXT)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd[::-1], lb[::-1], loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.17, wspace=0.45)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(DATA, f"fig_fp16_vs_fp32.{ext}"), dpi=300)
    print("wrote data/fig_fp16_vs_fp32.pdf / .png")


def main():
    rows = load()
    with open(os.path.join(DATA, "fp16_vs_fp32.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = summarize(rows)
    json.dump(s, open(os.path.join(DATA, "fp16_vs_fp32_summary.json"), "w"), indent=2)
    print(json.dumps(s, indent=2))
    plot(rows)


if __name__ == "__main__":
    main()
