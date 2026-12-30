"""Memory: HARP's model vs Deeploy's allocation, in FP32 and in FP16 (figure data/fig_memory.pdf/png).

Inputs (from scripts/mem_compare.py):
  data/memory_compare.csv       FP32: Deeploy code generation for the 78 L2 design-space points (the 6 L3 points left out)
  data/memory_compare_fp16.csv  FP16: Deeploy code generation for all 84 design-space points (all fit in L2 in FP16)
Each precision is compared with HARP sized in that precision: FP32 = HARP's estimate at 4-byte elements
(harp_pieces_A_fp32, 2 x harp_peak_layer_kb_fp16), FP16 = HARP as it is (2-byte elements).
Rows: FP32, FP16. Columns: (a) L1 tiles for A, HARP vs Deeploy; (b) L1 bytes, HARP's largest-layer footprint vs
Deeploy's L1 allocation; (c) L2 bytes, all LoRA tensors vs Deeploy's L2 allocation.

Usage (HARP's environment, from this folder): python scripts/plot_memory.py
"""
import collections
import csv
import json
import os

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sweep_points import SAMPLE  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data")
L1_KB = 128000 / 1024
L2_KB = 2000000 / 1024


def load(fname, prec):
    rows = []
    for r in csv.DictReader(open(os.path.join(DATA, fname))):
        if not r.get("deeploy_L1_bytes") or int(r.get("deeploy_L3_bytes") or 0) > 0:
            continue
        fp32 = prec == "fp32"
        rows.append({
            "model": r["model"], "point": (int(r["M"]), int(r["d_in"]), int(r["d_out"]), int(r["rank"])),
            "harp_tiles": int(r["harp_pieces_A_fp32" if fp32 else "harp_pieces_A"]),
            "deeploy_tiles": int(r["deeploy_tiles_A"]),
            "harp_kb": float(r["harp_peak_layer_kb_fp32" if fp32 else "harp_peak_layer_kb_fp16"]),
            "l1_kb": int(r["deeploy_L1_bytes"]) / 1024,
            "tensors_kb": float(r["tensors_kb_fp32" if fp32 else "tensors_kb_fp16"]),
            "l2_kb": int(r["deeploy_L2_bytes"]) / 1024,
        })
    return rows


def stats(rows):
    t = np.array([r["deeploy_tiles"] / r["harp_tiles"] for r in rows])
    l1 = np.array([r["l1_kb"] / L1_KB for r in rows])
    big = np.array([r["harp_kb"] > L1_KB for r in rows])
    l2 = np.array([r["l2_kb"] / r["tensors_kb"] for r in rows])
    return {
        "points": len(rows),
        "tiles_equal": int(np.sum(t == 1)), "tiles_within_1_5x": int(np.sum((t >= 1 / 1.5) & (t <= 1.5))),
        "tiles_deeploy_more": int(np.sum(t > 1)), "tiles_ratio_median": float(np.median(t)),
        "tiles_ratio_max": float(t.max()),
        "points_harp_layer_over_l1": int(big.sum()),
        "l1_fill_when_split_min": float(l1[big].min()) if big.any() else None,
        "l1_fill_when_split_max": float(l1[big].max()) if big.any() else None,
        "l1_over_capacity": int(np.sum(l1 > 1)), "l1_fill_max": float(l1.max()),
        "l1_over_harp_when_fits_median": float(np.median([r["l1_kb"] / r["harp_kb"] for r, b in zip(rows, big) if not b]))
        if (~big).any() else None,
        "l2_over_tensors_min": float(l2.min()), "l2_over_tensors_median": float(np.median(l2)),
        "l2_over_tensors_max": float(l2.max()),
    }


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots 1 and 4 of the reference palette, the precision colours of the other figures
    COL = {"fp32": "#f2a600", "fp16": "#257de0"}
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "axes.linewidth": 0.6, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42})
    sets = {"fp32": load("memory_compare.csv", "fp32"), "fp16": load("memory_compare_fp16.csv", "fp16")}
    l2_fp32 = {r["point"] for r in sets["fp32"]}
    summary = {p: {**stats(r),
                   "common_points": stats([x for x in r if x["point"] in l2_fp32]),
                   "sample_44": stats([x for x in r if x["point"] in set(SAMPLE)])} for p, r in sets.items()}

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.0))
    for row, prec in enumerate(("fp32", "fp16")):
        rows, s, c = sets[prec], summary[prec], COL[prec]
        P = prec.upper()

        # (a) tiles for A: size encodes how many points share a cell
        ax = axes[row, 0]
        cnt = collections.Counter((r["harp_tiles"], r["deeploy_tiles"]) for r in rows)
        xs, ys, ns = zip(*[(h, d, n) for (h, d), n in cnt.items()])
        ax.plot([0.7, 600], [0.7, 600], color=TEXT2, lw=0.7)
        ax.fill_between([0.7, 600], [0.7 / 1.5, 400], [1.05, 900], color=TEXT2, alpha=0.08, lw=0)
        ax.scatter(xs, ys, s=[10 + 16 * np.sqrt(n) for n in ns], color=c, edgecolor="white", linewidth=0.8, zorder=3)
        for (h, d), n in cnt.items():
            if n >= 4:
                ax.annotate(str(n), (h, d), xytext=(5, -2), textcoords="offset points", fontsize=5.8, color=TEXT2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.7, 600)
        ax.set_ylim(0.7, 600)
        ax.set_xlabel(f"HARP split count for A ({P})")
        ax.set_ylabel(f"Deeploy L1 tiles for A ({P})")
        ax.set_title(f"({'ad'[row]}) {P}: tiles for A, {s['points']} points", loc="left", fontsize=7.5, color=TEXT)
        sc = summary[prec]["common_points"]
        extra = f" ({sc['tiles_equal']} of the {sc['points']} FP32 points)" if sc["points"] != s["points"] else ""
        extra15 = f" ({sc['tiles_within_1_5x']})" if extra else ""
        ax.text(0.04, 0.96, f"equal: {s['tiles_equal']}{extra}\nwithin 1.5×: {s['tiles_within_1_5x']}{extra15}\n"
                f"median Deeploy ÷ HARP: {s['tiles_ratio_median']:.2f}", transform=ax.transAxes, va="top",
                fontsize=6.2, color=TEXT, linespacing=1.35)

        # (b) L1: HARP's footprint of the largest LoRA layer vs Deeploy's L1 allocation
        ax = axes[row, 1]
        ax.axhline(L1_KB, color=TEXT2, lw=0.7, ls=(0, (3, 2)))
        ax.text(9, L1_KB * 1.08, "L1 capacity 125 KB", fontsize=6, color=TEXT2)
        ax.plot([8, 3000], [8, 3000], color=TEXT2, lw=0.7)
        ins = [r for r in rows if r["point"] in l2_fp32]
        out = [r for r in rows if r["point"] not in l2_fp32]
        ax.scatter([r["harp_kb"] for r in ins], [r["l1_kb"] for r in ins], s=16, color=c, edgecolor="white",
                   linewidth=0.6, zorder=3)
        if out:
            ax.scatter([r["harp_kb"] for r in out], [r["l1_kb"] for r in out], s=18, facecolor="white", edgecolor=c,
                       linewidth=1.2, zorder=3, label="L3 in FP32")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(8, 3000)
        ax.set_ylim(20, 400)
        ax.set_xlabel(f"HARP largest-layer footprint (KB, {P})")
        ax.set_ylabel("Deeploy L1 allocated (KB)")
        ax.set_title(f"({'be'[row]}) {P}: L1", loc="left", fontsize=7.5, color=TEXT)
        ax.text(0.04, 0.96, f"over capacity: {s['l1_over_capacity']}\n(max {s['l1_fill_max'] * 100:.1f}%)",
                transform=ax.transAxes, va="top",
                fontsize=6.2, color=TEXT, linespacing=1.35)

        # (c) L2: all LoRA tensors vs Deeploy's L2 allocation
        ax = axes[row, 2]
        ax.plot([30, 3000], [30, 3000], color=TEXT2, lw=0.7)
        ax.axhline(L2_KB, color=TEXT2, lw=0.7, ls=(0, (3, 2)))
        ax.text(33, L2_KB * 1.12, "L2 capacity 1953 KB", fontsize=6, color=TEXT2)
        ax.scatter([r["tensors_kb"] for r in ins], [r["l2_kb"] for r in ins], s=16, color=c, edgecolor="white",
                   linewidth=0.6, zorder=3)
        if out:
            ax.scatter([r["tensors_kb"] for r in out], [r["l2_kb"] for r in out], s=18, facecolor="white",
                       edgecolor=c, linewidth=1.2, zorder=3, label="in L3 for FP32\n(1024×576→64)")
            ax.legend(loc="lower right", fontsize=6, handletextpad=0.3, borderaxespad=0.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(30, 3000)
        ax.set_ylim(30, 3000)
        ax.set_xlabel(f"All LoRA tensors (KB, {P})")
        ax.set_ylabel("Deeploy L2 allocated (KB)")
        ax.set_title(f"({'cf'[row]}) {P}: L2", loc="left", fontsize=7.5, color=TEXT)
        ax.text(0.04, 0.86, f"Deeploy ÷ tensors: {s['l2_over_tensors_min']:.2f}–{s['l2_over_tensors_max']:.2f}\n"
                f"median {s['l2_over_tensors_median']:.2f}", transform=ax.transAxes, va="top",
                fontsize=6.2, color=TEXT, linespacing=1.35)
        for ax in axes[row]:
            ax.grid(color=GRID, lw=0.5)
            ax.set_axisbelow(True)

    fig.text(0.01, 0.995, "HARP's memory model vs Deeploy's allocation (code generation). Solid line: equal; grey band: "
             "within 1.5×; marker size in (a, d): number of points", fontsize=6.3, color=TEXT2, va="top")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.91, bottom=0.09, wspace=0.42, hspace=0.55)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(DATA, f"fig_memory.{ext}"), dpi=300)
    json.dump(summary, open(os.path.join(DATA, "memory_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("wrote data/fig_memory.pdf / .png, data/memory_summary.json")


if __name__ == "__main__":
    main()
