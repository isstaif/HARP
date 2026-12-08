#!/usr/bin/env python3
"""
LoRA overhead on MobileBERT under SEQ and PAR mapping (headline metrics).

Reads the four HARP result logs:
    SEQ-MobileBERT, SEQ-MobileBERTLoRA, PAR-MobileBERT, PAR-MobileBERTLoRA
and writes mobilebert_lora_overhead_metrics.pdf and .png.

Usage:
    python plot_lora_overhead_metrics.py                         # logs two folders up (results/)
    python plot_lora_overhead_metrics.py --results ~/HARP/results --out ~/HARP/results/paper_figures/final
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------ parsing
PATTERNS = {
    "latency":    r"Total latency:\s*([\d.]+)",
    "throughput": r"Throughput:\s*([\d.]+)",
    "power":      r"Total avg power:\s*([\d.]+)",
    "energy":     r"Total energy:\s*([\d.]+)",
    "eff":        r"Energy efficiency:\s*([\d.]+)",
    "area":       r"Total area:\s*([\d.]+)",
}


def parse_log(path):
    with open(path) as f:
        text = f.read()
    out = {}
    for key, pat in PATTERNS.items():
        m = re.search(pat, text)
        if not m:
            raise ValueError(f"'{key}' not found in {path}")
        out[key] = float(m.group(1))
    return out


# ------------------------------------------------------------------ style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed TrueType fonts (IEEE/ACM friendly)
    "savefig.dpi": 300,
})

TXT = "#191919"
C_BASE = "#9c9c9c"     # MobileBERT
C_LORA = "#f47230"     # MobileBERT+LoRA
C_WORSE = "#c4441a"    # % label when LoRA makes the metric worse
C_NEUTRAL = "#555555"  # % label when LoRA improves it (or < 1% change)
FIG_W = 7.16           # double-column width (inches)
MODES = ["SEQ", "PAR"]
VARIANTS = [("Base", "MobileBERT", C_BASE), ("LoRA", "MobileBERT+LoRA", C_LORA)]

# (metric, y-label, value format, lower_is_better, panel title)
PANELS = [
    ("latency",    "Latency (ms)",            "{:.2f}", True,  "(a) Latency  (↓)"),
    ("throughput", "Throughput (Inf/s)",      "{:.1f}", False, "(b) Throughput  (↑)"),
    ("power",      "Avg. power (W)",          "{:.2f}", True,  "(c) Average power  (↓)"),
    ("energy",     "Energy / inference (mJ)", "{:.2f}", True,  "(d) Energy per inference  (↓)"),
    ("eff",        "Energy eff. (Inf/s/W)",   "{:.0f}", False, "(e) Energy efficiency  (↑)"),
    ("area",       "Area (mm²)",              "{:.1f}", True,  "(f) Area  (↓)"),
]


def panel(ax, D, metric, ylabel, fmt, lower_better, title):
    x = np.arange(len(MODES))
    w = 0.36
    for i, (v, label, color) in enumerate(VARIANTS):
        vals = [D[(m, v)][metric] for m in MODES]
        bars = ax.bar(x + (i - 0.5) * w, vals, w * 0.92, color=color,
                      edgecolor="white", linewidth=0.6, label=label)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val, fmt.format(val),
                    ha="center", va="bottom", fontsize=6.5, color=TXT)

    top = max(D[(m, v)][metric] for m in MODES for v, _, _ in VARIANTS)
    for xi, m in zip(x, MODES):
        pct = (D[(m, "LoRA")][metric] / D[(m, "Base")][metric] - 1) * 100
        worse = (pct > 0) == lower_better and abs(pct) >= 1
        ax.text(xi, top * 1.14, f"{pct:+.0f}%", ha="center", fontsize=7,
                fontweight="bold", color=C_WORSE if worse else C_NEUTRAL)

    ax.set_ylim(0, top * 1.3)
    ax.set_xticks(x, MODES)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.dirname(os.path.dirname(here)),
                    help="folder containing the four HARP result logs")
    ap.add_argument("--out", default=here, help="output folder")
    ap.add_argument("--name", default="mobilebert_lora_overhead_metrics", help="output file stem")
    args = ap.parse_args()

    D = {}
    for m in MODES:
        for v, _, _ in VARIANTS:
            fname = f"{m}-MobileBERT{'LoRA' if v == 'LoRA' else ''}"
            D[(m, v)] = parse_log(os.path.join(os.path.expanduser(args.results), fname))

    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, 4.0))
    for ax, spec in zip(axs.flat, PANELS):
        panel(ax, D, *spec)

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.4, w_pad=1.2)

    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out, f"{args.name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print("saved", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
