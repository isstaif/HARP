"""Paper figure from the sample sweep: Deeploy on RedMulE (measured, gvsoc) vs HARP, original and calibrated.

(a-c) Rank sweeps on MobileBERT's Q/K/O projection and on the CCT2/4 and CCT6/7 (CIFAR) projections:
      measured total, HARP's original prediction and the calibrated HARP model (calibrate.py).
(d)   One rank-8 point per shape family (log scale), with measured / predicted ratios for both models.

Usage: python plot_sample.py results.csv [calibration.json] [out_prefix]
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (dataviz references/palette.md), in fixed order
DEEPLOY = "#257de0"  # slot 1, blue
HARP = "#f47230"  # slot 2, orange
HARPCAL = "#00b894"  # slot 3, aqua
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

LBL_D = "Deeploy on RedMulE (measured)"
LBL_H = "HARP, original (predicted)"
LBL_C = "HARP, calibrated (predicted)"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.6,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "hatch.linewidth": 0.6,
})


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if r["status"] == "pass"]
    for r in rows:
        for k in ("M", "d_in", "d_out", "rank", "deeploy_total", "harp_total", "harp_cal_total",
                  "harp_cal_in_range"):
            r[k] = int(r[k])
    return rows


def panel_rank(ax, rows, shape, title, show_ylabel):
    """Measured vs original and calibrated HARP across rank for one shape."""
    q = sorted((r for r in rows if (r["M"], r["d_in"], r["d_out"]) == shape), key=lambda r: r["rank"])
    ax.set_title(title, loc="left", fontsize=7.5, color=TEXT)
    ax.set_xlabel("LoRA rank r")
    if show_ylabel:
        ax.set_ylabel("Latency (k cycles)")
    if len(q) < 2:
        ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", color=TEXT2)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    rk = np.array([r["rank"] for r in q])
    d = np.array([r["deeploy_total"] for r in q]) / 1e3
    h = np.array([r["harp_total"] for r in q]) / 1e3
    c = np.array([r["harp_cal_total"] for r in q]) / 1e3

    ax.plot(rk, h, color=HARP, lw=2, marker="s", ms=4.5, mec="white", mew=1, label=LBL_H)
    ax.plot(rk, c, color=HARPCAL, lw=1.5, ls=(0, (4, 2)), marker="^", ms=5, mec="white", mew=0.8, label=LBL_C)
    ax.plot(rk, d, color=DEEPLOY, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=LBL_D, zorder=3)

    rh, rc = d / h, d / c
    ax.text(0.03, 0.97, f"measured ÷ original: {rh.max():.1f}–{rh.min():.1f}×\n"
            f"measured ÷ calibrated: {rc.min():.2f}–{rc.max():.2f}×",
            transform=ax.transAxes, va="top", fontsize=6.2, color=TEXT, linespacing=1.4)
    ax.set_xticks([2, 8, 16, 32, 64])
    ax.set_xticks([4], minor=True)
    ax.set_xlim(0, 68)
    ax.set_ylim(0, max(d.max(), h.max(), c.max()) * 1.3)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def panel_shapes(ax, rows):
    pts = sorted((r for r in rows if r["rank"] == 8), key=lambda r: r["deeploy_total"])
    labels = [f"{r['shape_label']}\n{r['M']}×{r['d_in']}→{r['d_out']}" + ("" if r["harp_cal_in_range"] else " †")
              for r in pts]
    y = np.arange(len(pts))
    hgt = 0.26
    d = np.array([r["deeploy_total"] for r in pts]) / 1e3
    h = np.array([r["harp_total"] for r in pts]) / 1e3
    c = np.array([r["harp_cal_total"] for r in pts]) / 1e3
    ax.barh(y + hgt + 0.02, d, height=hgt, color=DEEPLOY, label=LBL_D)
    ax.barh(y, h, height=hgt, color=HARP, label=LBL_H)
    ax.barh(y - hgt - 0.02, c, height=hgt, color=HARPCAL, label=LBL_C,
            hatch=["" if r["harp_cal_in_range"] else "////" for r in pts], edgecolor="white", linewidth=0)
    for yi, di, hi, ci in zip(y, d, h, c):
        ax.text(di * 1.08, yi + hgt + 0.02, f"{di / hi:.1f}× | {di / ci:.2f}×", va="center", fontsize=6.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(2, 4000)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Latency (k cycles, log scale)", labelpad=2)
    ax.text(0.5, -0.30, "labels: measured ÷ original | measured ÷ calibrated      "
            "† outside the calibrated model's fitted range (d_in ≥ 1000)",
            transform=ax.transAxes, ha="center", fontsize=6.5, color=TEXT2)
    ax.set_title("(d) One shape per model family, rank 8", loc="left", fontsize=8, color=TEXT)
    ax.grid(axis="x", color=GRID, lw=0.6, which="major")
    ax.set_axisbelow(True)


RANK_PANELS = [
    ((128, 128, 128), "(a) MobileBERT Q/K/O\n128×128→128"),
    ((64, 128, 128), "(b) CCT2/4 (CIFAR)\n64×128→128"),
    ((256, 256, 256), "(c) CCT6/7 (CIFAR)\n256×256→256"),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = sys.argv[1]
    data = os.path.join(os.path.dirname(here), "data")
    cal_json = sys.argv[2] if len(sys.argv) > 2 else os.path.join(data, "calibration.json")
    prefix = sys.argv[3] if len(sys.argv) > 3 else os.path.join(data, "fig_sample")
    cal = json.load(open(cal_json))
    rows = load(src)

    fig = plt.figure(figsize=(7.16, 5.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], hspace=0.6, wspace=0.32)
    rank_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for i, (ax, (shape, title)) in enumerate(zip(rank_axes, RANK_PANELS)):
        panel_rank(ax, rows, shape, title, show_ylabel=(i == 0))
    panel_shapes(fig.add_subplot(gs[1, :]), rows)

    handles, labels = rank_axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in (LBL_D, LBL_H, LBL_C)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=3, fontsize=7,
               handlelength=2.4, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.955, f"calibrated HARP: {cal['alpha']:.2f} × HARP GEMM(A, B; r' = max(r, {cal['r_min']}))"
             f" + {cal['beta']:.2f} cycles × M·(d_in + 2·d_out)    "
             f"(fit on {cal['n_points']} points, mean error {cal['fit_mape'] * 100:.1f}%)",
             ha="center", fontsize=6.5, color=TEXT2)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.86, bottom=0.13)
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}.{ext}", dpi=300)
    print(f"wrote {prefix}.pdf / .png")


if __name__ == "__main__":
    main()
