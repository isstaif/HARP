"""Side-by-side figure: HARP's LoRA graph vs the ONNX graph Deeploy ran, for one projection, with the node
correspondence and the validation summary over all checked design-space points.

Reads data/graph_pairs.json and data/graph_validation.csv (written by validate_graphs.py).
Usage: python scripts/plot_graphs.py [model] [out_prefix]
       (HARP's environment; default model: MobileBERT Q/K/O at rank 8, XAB_SW_M128_128x8x8x128)
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

# Categorical slots of the reference palette, same assignment as the latency figure:
# Deeploy = slot 1 (blue), HARP = slot 2 (orange)
DEEPLOY = "#257de0"
HARP = "#f47230"
TEXT = "#191919"
TEXT2 = "#666666"
FILL = "#f6f6f6"

plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, lines, edge, dashed=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                linewidth=1.3, edgecolor=edge, facecolor=FILL if not dashed else "white",
                                linestyle=(0, (3, 2)) if dashed else "-"))
    ax.text(x, y + h / 2 - 0.022, title, ha="center", va="top", fontsize=7.5, color=TEXT, weight="bold")
    ax.text(x, y + h / 2 - 0.06, "\n".join(lines), ha="center", va="top", fontsize=6.6, color=TEXT,
            linespacing=1.35)


def arrow(ax, p, q, color=TEXT2, style="-|>", ls="-", lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def shp(s):
    return "×".join(map(str, s))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "XAB_SW_M128_128x8x8x128"
    prefix = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "fig_graphs")
    pairs = json.load(open(os.path.join(DATA, "graph_pairs.json")))
    rows = list(csv.DictReader(open(os.path.join(DATA, "graph_validation.csv"))))
    row = next(r for r in rows if r["model"] == model)
    hn, on, osh = pairs[model]["harp"], pairs[model]["onnx"], pairs[model]["onnx_shapes"]
    A, B, G, base = hn["fc_base_loraA"], hn["fc_base_loraB"], hn["fc_base_lora"], hn["fc_base"]
    mm = next(n for n in on if n["op"] == "MatMul")
    gm = next(n for n in on if n["op"] == "Gemm")
    M, d_in, d_out, r = (int(row[k]) for k in ("M", "d_in", "d_out", "rank"))

    fig = plt.figure(figsize=(7.16, 5.6))
    ax = fig.add_axes([0, 0.31, 1, 0.69])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.25, 0.975, "HARP graph (models/model_trial.py, _add_lora)", ha="center", va="top", fontsize=8.5,
            color=TEXT, weight="bold")
    ax.text(0.75, 0.975, "Deeploy graph (ONNX it compiled for RedMulE)", ha="center", va="top", fontsize=8.5,
            color=TEXT, weight="bold")
    ax.text(0.5, 0.925, f"{row['shape_label']}: M = {M}, d_in = {d_in}, d_out = {d_out}, rank r = {r}",
            ha="center", va="top", fontsize=7.5, color=TEXT2)
    ax.plot([0.5, 0.5], [0.22, 0.89], color="#dddddd", lw=0.8)

    # HARP side
    bw, bh = 0.2, 0.15
    box(ax, 0.245, 0.83, 0.22, 0.09, "layer input x", [f"({M}, {d_in})"], HARP, dashed=True)
    box(ax, 0.12, 0.47, bw, bh, "fc_base  ·  \"fc\"", ["analog (ACIM) layer", f"({d_in},) → ({d_out},)",
                                                       f"× {M} rows"], HARP, dashed=True)
    box(ax, 0.37, 0.64, bw, bh, "A  ·  \"gemm\"", [f"({shp(A['in'])}) → ({shp(A['out'])})", "digital (PMCA_RED)"],
        HARP)
    box(ax, 0.37, 0.42, bw, bh, "B  ·  \"gemm\"", [f"({shp(B['in'])}) → ({shp(B['out'])})", "digital (PMCA_RED)"],
        HARP)
    box(ax, 0.245, 0.13, 0.26, 0.13, "merge  ·  \"LoRAresidual\"", [f"fc_base + B  ({shp(G['out'])})",
                                                                    "elementwise sum"], HARP)
    arrow(ax, (0.20, 0.785), (0.12, 0.545))
    arrow(ax, (0.29, 0.785), (0.37, 0.715))
    arrow(ax, (0.37, 0.565), (0.37, 0.495))
    arrow(ax, (0.12, 0.395), (0.19, 0.195))
    arrow(ax, (0.37, 0.345), (0.30, 0.195))

    # Deeploy side
    box(ax, 0.745, 0.83, 0.22, 0.09, "lora_in  (graph input)", [f"[{shp(osh['lora_in'])}]"], DEEPLOY, dashed=True)
    box(ax, 0.81, 0.64, 0.27, bh, "MatMul", [f"[{shp(osh['lora_in'])}] · W_down [{shp(osh[mm['inputs'][1]])}]",
                                            f"→ [{shp(osh[mm['outputs'][0]])}]   on RedMulE"], DEEPLOY)
    box(ax, 0.63, 0.40, 0.21, 0.15, "analog_base  (graph input)", [f"[{shp(osh['analog_base'])}]",
                                                                   "analog layer output,", "computed outside Deeploy"],
        DEEPLOY, dashed=True)
    box(ax, 0.81, 0.14, 0.30, 0.17, "Gemm  (B + merge, fused)",
        [f"[{shp(osh[mm['outputs'][0]])}] · W_up [{shp(osh[gm['inputs'][1]])}]",
         f"+ C = analog_base [{shp(osh['analog_base'])}]",
         f"α = β = 1  →  lora_out [{shp(osh['lora_out'])}]", "on RedMulE (Z = X·W + Y)"], DEEPLOY)
    arrow(ax, (0.78, 0.785), (0.80, 0.715))
    arrow(ax, (0.88, 0.565), (0.88, 0.225))
    arrow(ax, (0.66, 0.325), (0.74, 0.225))

    # correspondence (dashed, grey)
    def link(p, q, lab, lp, rad=0.0):
        arrow(ax, p, q, color=TEXT2, style="<|-|>", ls=(0, (2, 2)), lw=0.8, rad=rad)
        ax.text(*lp, lab, ha="center", fontsize=6.4, color=TEXT2,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    link((0.47, 0.64), (0.675, 0.64), "A ↔ MatMul", (0.575, 0.665))
    link((0.13, 0.395), (0.56, 0.325), "fc_base output ↔ analog_base", (0.43, 0.27), rad=0.28)
    link((0.375, 0.12), (0.66, 0.12), "B + merge ↔ Gemm(C)", (0.52, 0.145))

    # validation table
    tx = fig.add_axes([0.06, 0.015, 0.88, 0.27])
    tx.axis("off")
    checks = [("structure", "one-to-one node mapping and edges"),
              ("shapes", "every tensor shape agrees"),
              ("work", "MACs / element ops of A, B, merge agree"),
              ("data", "M·(d_in + 2·d_out) = ONNX input + output elements"),
              ("numerics", "HARP semantics with the ONNX weights = Deeploy reference & onnxruntime"),
              ("identity", "models hash equal to the ones Deeploy ran"),
              ("coverage", "shape occurs in HARP's MobileBERT / CCT / ResNet graphs")]
    n = len(rows)
    cells = []
    for k, desc in checks:
        vals = [x[k] for x in rows if x.get(k, "") != ""]
        cells.append([k, desc, f"{sum(v == '1' for v in vals)} / {len(vals)}" if vals else "n/a"])
    errs = [float(x["max_err_vs_reference"]) for x in rows if x.get("max_err_vs_reference")]
    cells.append(["all checks", f"max |HARP semantics − reference| = {max(errs):.1e}",
                  f"{sum(x['all_checks'] == '1' for x in rows)} / {n}"])
    t = tx.table(cellText=cells, colLabels=["check", f"over all {n} design-space points", "pass"],
                 colWidths=[0.14, 0.72, 0.14], loc="center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(6.6)
    t.scale(1, 1.08)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#dddddd")
        c.set_linewidth(0.5)
        if i == 0:
            c.set_text_props(weight="bold", color=TEXT)
            c.set_facecolor(FILL)
        if j == 2 and i > 0:
            c._loc = "center"
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}.{ext}", dpi=300)
    print(f"wrote {prefix}.pdf / .png")


if __name__ == "__main__":
    main()
