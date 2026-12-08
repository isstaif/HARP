#!/usr/bin/env python3
"""
LoRA overhead figures for ResNet18 / ResNet50 (PAR mapping), in the same style
as the MobileBERT LoRA overhead figures.

  resnet_lora_overhead_metrics   : latency, throughput, avg power,
                                   energy, energy efficiency, area
  resnet_lora_overhead_breakdown : (a) energy breakdown per unit
                                   (b) busy time per hardware unit

Reads: PAR-ResNet18, PAR-ResNet18LoRA, PAR-ResNet50, PAR-ResNet50LoRA

Usage:
    python plot_resnet_lora_overhead.py
    python plot_resnet_lora_overhead.py --results ~/HARP/results --out ~/HARP/results/paper_figures/final
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

MODELS = ["ResNet18", "ResNet50"]
VARIANTS = [("Base", C_BASE := "#9c9c9c"), ("LoRA", C_LORA := "#f47230")]
UNITS = ["ACIM", "DAs", "Link", "DDR"]       # DDR is absent in ResNet logs -> 0


# ------------------------------------------------------------------ parsing
def _num(pat, text, what, path, optional=False):
    m = re.search(pat, text)
    if not m:
        if optional:
            return 0.0
        raise ValueError(f"'{what}' not found in {path}")
    return float(m.group(1))


def parse_log(path):
    with open(path) as f:
        t = f.read()
    d = {k: _num(p, t, k, path) for k, p in {
        "latency":    r"Total latency:\s*([\d.]+)",
        "throughput": r"Throughput:\s*([\d.]+)",
        "power":      r"Total avg power:\s*([\d.]+)",
        "energy":     r"Total energy:\s*([\d.]+)",
        "eff":        r"Energy efficiency:\s*([\d.]+)",
        "area":       r"Total area:\s*([\d.]+)",
    }.items()}
    eb = t.split("Energy Breakdown Higher Level")[1]
    ub = t.split("busy-time; util")[1]
    for u in UNITS:
        d["E_" + u] = _num(rf"{u}\s*:\s*([\d.]+) mJ", eb, u, path, optional=True)
        d["busy_" + u] = _num(rf"{u}\s*:\s*([\d.]+) ms", ub, u, path, optional=True)
    return d


# ------------------------------------------------------------------ style
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "hatch.linewidth": 0.6,
})
TXT, C_WORSE, C_NEUTRAL = "#191919", "#c4441a", "#555555"
C_UNIT = {"DAs": "#257de0", "DDR": "#00b894", "ACIM": "#f2a600", "Link": "#6a4ce2"}
UNIT_NAME = {"DAs": "Digital accel.", "DDR": "DDR", "ACIM": "Analog CIM", "Link": "Link"}
FIG_W = 7.16


def pct_label(new, old):
    return f"{(new / old - 1) * 100:+.0f}%"


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("saved", p)
    plt.close(fig)


# ------------------------------------------------------------------ Fig 6
PANELS = [
    ("latency",    "Latency (ms)",            "{:.2f}", True,  "(a) Latency  (↓)"),
    ("throughput", "Throughput (Inf/s)",      "{:.1f}", False, "(b) Throughput  (↑)"),
    ("power",      "Avg. power (W)",          "{:.3f}", True,  "(c) Average power  (↓)"),
    ("energy",     "Energy / inference (mJ)", "{:.3f}", True,  "(d) Energy per inference  (↓)"),
    ("eff",        "Energy eff. (Inf/s/W)",   "{:.0f}", False, "(e) Energy efficiency  (↑)"),
    ("area",       "Area (mm²)",              "{:.1f}", True,  "(f) Area  (↓)"),
]


def fig6(D, out):
    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, 4.0))
    for ax, (k, ylabel, fmt, lower_better, title) in zip(axs.flat, PANELS):
        x = np.arange(len(MODELS)); w = 0.36
        for i, (v, c) in enumerate(VARIANTS):
            vals = [D[(m, v)][k] for m in MODELS]
            bars = ax.bar(x + (i - 0.5) * w, vals, w * 0.92, color=c, edgecolor="white",
                          linewidth=0.6, label="Base model" if v == "Base" else "+LoRA (r=8)")
            for b, val in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, val, fmt.format(val),
                        ha="center", va="bottom", fontsize=6.3, color=TXT)
        top = max(D[(m, v)][k] for m in MODELS for v, _ in VARIANTS)
        for xi, m in zip(x, MODELS):
            new, old = D[(m, "LoRA")][k], D[(m, "Base")][k]
            pct = (new / old - 1) * 100
            worse = (pct > 0) == lower_better and abs(pct) >= 1
            ax.text(xi, top * 1.14, pct_label(new, old), ha="center", fontsize=7,
                    fontweight="bold", color=C_WORSE if worse else C_NEUTRAL)
        ax.set_ylim(0, top * 1.3)
        ax.set_xticks(x, MODELS)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.4, w_pad=1.2)
    save(fig, out, "resnet_lora_overhead_metrics")


# ------------------------------------------------------------------ Fig 9
CONFIGS = [(m, v) for m in MODELS for v, _ in VARIANTS]


def bar_style(model, var):
    """colour = variant (gray Base / orange LoRA); hatch = ResNet18, solid = ResNet50."""
    c = C_LORA if var == "LoRA" else C_BASE
    if model == "ResNet18":
        return dict(facecolor="white", edgecolor=c, hatch="////", linewidth=0.9)
    return dict(facecolor=c, edgecolor="white", linewidth=0.6)


def fig9(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.6))

    # (a) energy breakdown, stacked
    ax = axs[0]
    xpos = np.array([0, 0.8, 2.0, 2.8])
    units = [u for u in ["DAs", "DDR", "ACIM", "Link"] if any(D[c]["E_" + u] > 0 for c in CONFIGS)]
    bottom = np.zeros(4)
    for u in units:
        v = np.array([D[c]["E_" + u] for c in CONFIGS])
        ax.bar(xpos, v, 0.65, bottom=bottom, color=C_UNIT[u], edgecolor="white",
               linewidth=0.8, label=UNIT_NAME[u])
        bottom += v
    for xp, c, top in zip(xpos, CONFIGS, bottom):
        tot = D[c]["energy"]
        lab = f"{tot:.3f}" if tot < 1 else f"{tot:.2f}"
        if c[1] == "LoRA":
            lab += f"\n({pct_label(tot, D[(c[0], 'Base')]['energy'])})"
        ax.text(xp, top + bottom.max() * 0.015, lab, ha="center", va="bottom", fontsize=6.2,
                color=C_WORSE if c[1] == "LoRA" else TXT)
    ax.set_xticks(xpos, ["Base", "+LoRA", "Base", "+LoRA"])
    for xc, m in zip([0.4, 2.4], MODELS):
        ax.text(xc, -0.17, m, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, bottom.max() * 1.6)
    ax.set_ylabel("Energy / inference (mJ)")
    ax.set_title("(a) Energy breakdown")
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper left",
              handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)

    # (b) busy time per hardware unit
    ax = axs[1]
    busy_units = [u for u in UNITS if any(D[c]["busy_" + u] > 0 for c in CONFIGS)]
    x = np.arange(len(busy_units)); w = 0.2
    for i, (m, v) in enumerate(CONFIGS):
        vals = [D[(m, v)]["busy_" + u] for u in busy_units]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, **bar_style(m, v))
        if v == "LoRA":
            for xi, u, val in zip(x, busy_units, vals):
                old = D[(m, "Base")]["busy_" + u]
                if abs(val - old) >= 0.01:
                    ax.text(xi + (i - 1.5) * w, val, f"{val - old:+.2f}", ha="center",
                            va="bottom", fontsize=5.8, color=C_WORSE, rotation=90)
    ax.set_xticks(x, [UNIT_NAME[u] for u in busy_units])
    ax.set_ylabel("Busy time (ms)")
    ax.set_ylim(0, max(D[c]["busy_" + u] for c in CONFIGS for u in busy_units) * 1.3)
    ax.set_title("(b) Hardware-unit busy time  (Δ in ms)")

    handles = [Patch(**bar_style(m, v), label=f"{m} {'Base' if v == 'Base' else '+LoRA'}")
               for m, v in CONFIGS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    save(fig, out, "resnet_lora_overhead_breakdown")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.dirname(os.path.dirname(here)))
    ap.add_argument("--out", default=here)
    args = ap.parse_args()

    res = os.path.expanduser(args.results)
    D = {(m, v): parse_log(os.path.join(res, f"PAR-{m}{'LoRA' if v == 'LoRA' else ''}"))
         for m in MODELS for v, _ in VARIANTS}
    out = os.path.expanduser(args.out)
    fig6(D, out)
    fig9(D, out)


if __name__ == "__main__":
    main()
