#!/usr/bin/env python3
"""
LoRA overhead figures comparing two ResNets (PAR mapping), in the same style
as the MobileBERT LoRA overhead figures. Default: ResNet18 vs ResNet34.

  resnet_lora_overhead_metrics   : latency, throughput, avg power,
                                   energy, energy efficiency, area
  resnet_lora_overhead_breakdown : (a) energy breakdown per unit
                                   (b) busy time per hardware unit

Percentages compare the LoRA variants: second model +LoRA relative to first
model +LoRA.

Reads PAR-<model> and PAR-<model>LoRA for each model, and stops if a log was
produced by a different model than its file name says.

The default pair is saved under the names above; any other pair gets a suffix,
e.g. resnet_lora_overhead_metrics_ResNet18_ResNet50.

Usage:
    python plot_resnet_lora_overhead.py
    python plot_resnet_lora_overhead.py --models ResNet18 ResNet50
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

SUPPORTED = ["ResNet18", "ResNet34", "ResNet50"]
DEFAULT_MODELS = ["ResNet18", "ResNet34"]
VARIANTS = ["Base", "LoRA"]
# Same palette as the CIFAR-10-C accuracy figures
C_BASE = "#9a9a9a"                           # "Analog, no fine-tune"
C_LORA = {                                   # r=8 shade of each architecture's colour
    "ResNet18": "#418ee4",                   # base colour #257de0
    "ResNet34": "#f5844b",                   # base colour #f47230
    "ResNet50": "#21c1a2",                   # base colour #00b894
}
UNITS = ["ACIM", "DAs", "Link", "DDR"]       # DDR is absent in ResNet logs -> 0


# ------------------------------------------------------------------ parsing
def _num(pat, text, what, path, optional=False):
    m = re.search(pat, text)
    if not m:
        if optional:
            return 0.0
        raise ValueError(f"'{what}' not found in {path}")
    return float(m.group(1))


def parse_log(path, model):
    with open(path) as f:
        t = f.read()
    m = re.search(r"^MODEL:\s*(\S+)", t, re.M)
    if not m:
        raise ValueError(f"'MODEL' not found in {path}")
    if m.group(1) != model:
        raise ValueError(f"{path} is a {m.group(1)} run, expected {model}; "
                         f"re-run HARP with MODEL: {model}")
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
# Unit colours avoid the blue / orange / green that identify the architectures
C_UNIT = {"DAs": "#6a4ce2", "DDR": "#8c564b", "ACIM": "#f2c230", "Link": "#d6459b"}
UNIT_NAME = {"DAs": "Digital accel.", "DDR": "DDR", "ACIM": "Analog CIM", "Link": "Link"}
FIG_W = 7.16


def pct_label(new, old):
    pct = round((new / old - 1) * 100)
    return f"{pct:+d}%" if pct else "0%"


def compare_note(models):
    return f"Percentages: {models[1]} +LoRA relative to {models[0]} +LoRA"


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


def bar_color(model, var):
    return C_LORA[model] if var == "LoRA" else C_BASE


def fig6(D, models, out, suffix=""):
    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, 4.0))
    for ax, (k, ylabel, fmt, lower_better, title) in zip(axs.flat, PANELS):
        x = np.arange(len(models)); w = 0.36
        for i, v in enumerate(VARIANTS):
            vals = [D[(m, v)][k] for m in models]
            bars = ax.bar(x + (i - 0.5) * w, vals, w * 0.92,
                          color=[bar_color(m, v) for m in models], edgecolor="white", linewidth=0.6)
            for b, val in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, val, fmt.format(val),
                        ha="center", va="bottom", fontsize=6.3, color=TXT)
        top = max(D[(m, v)][k] for m in models for v in VARIANTS)
        # bracket: second model +LoRA relative to first model +LoRA
        old, new = (D[(m, "LoRA")][k] for m in models)
        pct = (new / old - 1) * 100
        worse = (pct > 0) == lower_better and abs(pct) >= 1
        x0, x1 = x + 0.5 * w
        yb = top * 1.14
        ax.plot([x0, x0, x1, x1], [yb - top * 0.03, yb, yb, yb - top * 0.03],
                color=C_NEUTRAL, linewidth=0.7, clip_on=False)
        ax.text((x0 + x1) / 2, yb + top * 0.015, pct_label(new, old), ha="center", va="bottom",
                fontsize=7, fontweight="bold", color=C_WORSE if worse else C_NEUTRAL)
        ax.set_ylim(0, top * 1.3)
        ax.set_xticks(x, models)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    handles = [Patch(color=C_BASE, label="Base model")] + \
              [Patch(color=C_LORA[m], label=f"{m} +LoRA (r=8)") for m in models]
    fig.text(0.5, -0.005, compare_note(models), ha="center", va="top", fontsize=6.5, color=C_NEUTRAL)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.4, w_pad=1.2)
    save(fig, out, "resnet_lora_overhead_metrics" + suffix)


# ------------------------------------------------------------------ Fig 9
def bar_style(model, var, hatched):
    """gray = Base, architecture colour = LoRA; hatch = first model, solid = second."""
    c = bar_color(model, var)
    if hatched:
        return dict(facecolor="white", edgecolor=c, hatch="////", linewidth=0.9)
    return dict(facecolor=c, edgecolor="white", linewidth=0.6)


def fig9(D, models, out, suffix=""):
    configs = [(m, v) for m in models for v in VARIANTS]
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.6))

    # (a) energy breakdown, stacked
    ax = axs[0]
    xpos = np.array([0, 0.8, 2.0, 2.8])
    units = [u for u in ["DAs", "DDR", "ACIM", "Link"] if any(D[c]["E_" + u] > 0 for c in configs)]
    bottom = np.zeros(4)
    for u in units:
        v = np.array([D[c]["E_" + u] for c in configs])
        ax.bar(xpos, v, 0.65, bottom=bottom, color=C_UNIT[u], edgecolor="white",
               linewidth=0.8, label=UNIT_NAME[u])
        bottom += v
    for xp, c, top in zip(xpos, configs, bottom):
        tot = D[c]["energy"]
        lab = f"{tot:.3f}" if tot < 1 else f"{tot:.2f}"
        compared = c == (models[1], "LoRA")
        if compared:
            lab += f"\n({pct_label(tot, D[(models[0], 'LoRA')]['energy'])})"
        ax.text(xp, top + bottom.max() * 0.015, lab, ha="center", va="bottom", fontsize=6.2,
                color=C_WORSE if compared and tot > D[(models[0], "LoRA")]["energy"] else TXT)
    ax.set_xticks(xpos, ["Base", "+LoRA", "Base", "+LoRA"])
    for xc, m in zip([0.4, 2.4], models):
        ax.text(xc, -0.17, m, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, bottom.max() * 1.6)
    ax.set_ylabel("Energy / inference (mJ)")
    ax.set_title("(a) Energy breakdown")
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper left",
              handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)

    # (b) busy time per hardware unit
    ax = axs[1]
    busy_units = [u for u in UNITS if any(D[c]["busy_" + u] > 0 for c in configs)]
    x = np.arange(len(busy_units)); w = 0.2
    for i, (m, v) in enumerate(configs):
        vals = [D[(m, v)]["busy_" + u] for u in busy_units]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, **bar_style(m, v, m == models[0]))
        if (m, v) == (models[1], "LoRA"):
            for xi, u, val in zip(x, busy_units, vals):
                old = D[(models[0], "LoRA")]["busy_" + u]
                if old > 0:
                    ax.text(xi + (i - 1.5) * w, val, pct_label(val, old), ha="center", va="bottom",
                            fontsize=6.2, color=C_WORSE if val > old else TXT)
    ax.set_xticks(x, [UNIT_NAME[u] for u in busy_units])
    ax.set_ylabel("Busy time (ms)")
    ax.set_ylim(0, max(D[c]["busy_" + u] for c in configs for u in busy_units) * 1.3)
    ax.set_title("(b) Hardware-unit busy time")

    fig.text(0.5, 0.0, compare_note(models), ha="center", va="top", fontsize=6.5, color=C_NEUTRAL)
    handles = [Patch(**bar_style(m, v, m == models[0]), label=f"{m} {'Base' if v == 'Base' else '+LoRA'}")
               for m, v in configs]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    save(fig, out, "resnet_lora_overhead_breakdown" + suffix)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.dirname(here))
    ap.add_argument("--out", default=here)
    ap.add_argument("--models", nargs=2, choices=SUPPORTED, default=DEFAULT_MODELS,
                    metavar=("MODEL_A", "MODEL_B"),
                    help=f"two models to compare, from {', '.join(SUPPORTED)} "
                         f"(default: {' '.join(DEFAULT_MODELS)})")
    args = ap.parse_args()
    models = args.models
    if models[0] == models[1]:
        ap.error("--models needs two different models")

    res = os.path.expanduser(args.results)
    D = {(m, v): parse_log(os.path.join(res, f"PAR-{m}{'LoRA' if v == 'LoRA' else ''}"), m)
         for m in models for v in VARIANTS}
    out = os.path.expanduser(args.out)
    suffix = "" if models == DEFAULT_MODELS else "_" + "_".join(models)
    fig6(D, models, out, suffix)
    fig9(D, models, out, suffix)


if __name__ == "__main__":
    main()
