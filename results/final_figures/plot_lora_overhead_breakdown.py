#!/usr/bin/env python3
"""
Where the LoRA overhead on MobileBERT comes from (SEQ and PAR mapping).

  (a) Energy breakdown per hardware unit (stacked, sums to total energy)
  (b) Per-operator busy time

Reads the four HARP result logs:
    SEQ-MobileBERT, SEQ-MobileBERTLoRA, PAR-MobileBERT, PAR-MobileBERTLoRA
and writes mobilebert_lora_overhead_breakdown.pdf and .png.

Usage:
    python plot_lora_overhead_breakdown.py
    python plot_lora_overhead_breakdown.py --results ~/HARP/results --out ~/HARP/results/paper_figures/final
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

UNITS = ["ACIM", "DAs", "Link", "DDR"]


# ------------------------------------------------------------------ parsing
def _num(pat, text, what, path):
    m = re.search(pat, text)
    if not m:
        raise ValueError(f"'{what}' not found in {path}")
    return float(m.group(1))


def parse_log(path):
    with open(path) as f:
        t = f.read()
    d = {
        "energy":   _num(r"Total energy:\s*([\d.]+)", t, "Total energy", path),
        "lat_emb":  _num(r"Embedding\s*:\s*([\d.]+)", t, "Embedding", path),
        "lat_attn": _num(r"Attention\s*:\s*([\d.]+)", t, "Attention", path),
        "lat_fc":   _num(r"\bFC\s*:\s*([\d.]+)", t, "FC", path),
    }
    energy_block = t.split("Energy Breakdown Higher Level")[1]
    for u in UNITS:
        d["E_" + u] = _num(rf"{u}\s*:\s*([\d.]+) mJ", energy_block, f"{u} energy", path)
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
TXT = "#191919"
C_BASE, C_LORA = "#9c9c9c", "#f47230"   # same as Fig 6
C_WORSE = "#c4441a"
# energy-unit colours (orange left out so it keeps meaning "LoRA")
C_UNIT = {"DAs": "#257de0", "DDR": "#00b894", "ACIM": "#f2a600", "Link": "#6a4ce2"}
UNIT_NAME = {"DAs": "Digital accel.", "DDR": "DDR", "ACIM": "Analog CIM", "Link": "Link"}
FIG_W = 7.16

# bar order: SEQ-Base, SEQ-LoRA, PAR-Base, PAR-LoRA
CONFIGS = [("SEQ", "Base"), ("SEQ", "LoRA"), ("PAR", "Base"), ("PAR", "LoRA")]


def style(mode, var):
    """Fill/hatch encoding: colour = model variant, hatch = SEQ, solid = PAR."""
    c = C_LORA if var == "LoRA" else C_BASE
    if mode == "SEQ":
        return dict(facecolor="white", edgecolor=c, hatch="////", linewidth=0.9)
    return dict(facecolor=c, edgecolor="white", linewidth=0.6)


def grouped(ax, D, keys, names, ylabel, delta="pct", fmt="{:.1f}"):
    """Four bars per category; annotate LoRA bars with % change vs. Base."""
    x = np.arange(len(keys))
    w = 0.2
    for i, (mode, var) in enumerate(CONFIGS):
        vals = [D[(mode, var)][k] for k in keys]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, **style(mode, var))
        if var == "LoRA":
            for xi, k, v in zip(x, keys, vals):
                b = D[(mode, "Base")][k]
                diff = (v / b - 1) * 100 if delta == "pct" else v - b
                if abs(diff) < 1:
                    continue
                unit = "%" if delta == "pct" else ""
                ax.text(xi + (i - 1.5) * w, v, f"{diff:+.0f}{unit}", ha="center",
                        va="bottom", fontsize=5.8, color=C_WORSE if diff > 0 and delta == "pct" else TXT,
                        rotation=90)
    ax.set_xticks(x, names)
    ax.set_ylabel(ylabel)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.dirname(os.path.dirname(here)))
    ap.add_argument("--out", default=here)
    ap.add_argument("--name", default="mobilebert_lora_overhead_breakdown")
    args = ap.parse_args()

    D = {}
    for mode, var in CONFIGS:
        fname = f"{mode}-MobileBERT{'LoRA' if var == 'LoRA' else ''}"
        D[(mode, var)] = parse_log(os.path.join(os.path.expanduser(args.results), fname))

    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.6))

    # ---- (a) energy breakdown: stacked, x = SEQ{Base,LoRA}  PAR{Base,LoRA}
    ax = axs[0]
    xpos = np.array([0, 0.8, 2.0, 2.8])
    stack = ["DAs", "DDR", "ACIM", "Link"]
    bottom = np.zeros(4)
    for u in stack:
        v = np.array([D[c]["E_" + u] for c in CONFIGS])
        ax.bar(xpos, v, 0.65, bottom=bottom, color=C_UNIT[u], edgecolor="white",
               linewidth=0.8, label=UNIT_NAME[u])
        bottom += v
    for xp, c, top in zip(xpos, CONFIGS, bottom):
        tot = D[c]["energy"]
        lab = f"{tot:.2f}"
        if c[1] == "LoRA":
            pct = (tot / D[(c[0], "Base")]["energy"] - 1) * 100
            lab += f"\n({pct:+.0f}%)"
        ax.text(xp, top + 0.08, lab, ha="center", va="bottom", fontsize=6.2,
                color=C_WORSE if c[1] == "LoRA" else TXT)
    ax.set_xticks(xpos, ["Base", "+LoRA", "Base", "+LoRA"])
    for xc, m in zip([0.4, 2.4], ["SEQ", "PAR"]):
        ax.text(xc, -0.17, m, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, bottom.max() * 1.6)
    ax.set_ylabel("Energy / inference (mJ)")
    ax.set_title("(a) Energy breakdown")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper left",
              handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)

    # ---- (b) operator busy time
    grouped(axs[1], D, ["lat_emb", "lat_attn", "lat_fc"],
            ["Embed.", "Attention", "FC\n(+LoRA)"], "Operator busy time (ms)")
    axs[1].set_ylim(0, max(D[c]["lat_fc"] for c in CONFIGS) * 1.25)
    axs[1].set_title("(b) Operator latency")

    # ---- shared legend for the bar encoding in (b)
    handles = [Patch(**style(m, v), label=f"{m} {'MobileBERT' if v == 'Base' else '+LoRA'}")
               for m, v in CONFIGS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)

    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out, f"{args.name}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("saved", p)
    plt.close(fig)


if __name__ == "__main__":
    main()
