#!/usr/bin/env python3
"""
ResNet execution timeline of one residual block (default b0) for
ResNet18 / ResNet50, with and without LoRA (all PAR mapping).

A static, paper-ready rendering in the style of trace_timeline_viewer.html
(same trace-line regexes, residual de-duplication, lane ordering and palette),
extended for ResNet traces:
  * an op scheduled on several tiles ("on Chip0/ACIMTile[1,0],Chip0/ACIMTile[2,0]")
    is drawn on every tile it occupies (the viewer shows that as one combined lane);
  * ResNet op categories (conv_a / conv_b / conv_c / proj / residual / LoRA);
  * ops that overlap on the same lane are drawn on stacked sub-rows so none is hidden.
"Scheduled layer split ..._fit_rN" lines are ignored, exactly as in the viewer
(their parent ..._splitN op already covers them).

Layout: rows = ResNet18 / ResNet50 (one time axis shared by all panels),
        columns = base / +LoRA (shared lanes within a row).

Writes resnet_trace_timeline.pdf and .png (b0); other block sets get a
suffix, e.g. resnet_trace_timeline_b0_b1.

Usage:
    python plot_resnet_trace_timeline.py               # block b0, logs two folders up (results/)
    python plot_resnet_trace_timeline.py --blocks 0,1  # b0 and b1 (b1 lighter)
    python plot_resnet_trace_timeline.py --results ~/HARP/results --out ~/HARP/results/paper_figures/final
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

BLOCKS = (0,)

# ------------------------------------------------------------------ parsing
RE_S = re.compile(r"^Scheduled\s+(residual\s+)?(\S+)\s+on\s+(\S+)\s+@\s*([\d.eE+-]+)\s+dur=([\d.eE+-]+)")


def split_resources(field):
    # "Chip0/ACIMTile[1,0],Chip0/ACIMTile[2,0]" -> ["ACIMTile[1,0]", "ACIMTile[2,0]"]
    return re.findall(r"[A-Za-z_]+\[[^\]]*\]", field) or [field.split("/")[-1]]


def category(name):
    n = name.lower()
    if "lora" in n:
        return "lora"
    if n.startswith("residual") or n.startswith("res_"):
        return "res"
    for k in ("conv_a", "conv_b", "conv_c", "proj"):
        if "fc_" + k in n:
            return k
    if "conv1" in n:
        return "stem"
    return "other"


def block_of(name):
    m = re.search(r"_b(\d+)", name)
    return int(m.group(1)) if m else -1


def parse(path):
    raw, resid = [], []
    with open(path) as f:
        for line in f:
            m = RE_S.match(line)
            if not m:
                continue
            for r in split_resources(m[3]):
                o = dict(name=m[2], res=r, s=float(m[4]), d=float(m[5]))
                (resid if m[1] else raw).append(o)
    names = {o["name"] for o in raw}
    raw += [r for r in resid if r["name"] + "_chunk0" not in names]
    for o in raw:
        o["cat"] = category(o["name"])
        o["blk"] = block_of(o["name"])
    return raw


def lane_rank(r):
    if re.match(r"^(DDR|SRAM|HBM)", r, re.I):
        return 0
    if re.match(r"^(PMCA|DA|NPU|PE)", r, re.I):
        return 1
    if re.match(r"^Link", r, re.I):
        return 2
    if re.search(r"Tile", r, re.I):
        return 4
    return 3


def lane_key(r):
    nums = [int(x) for x in re.findall(r"\d+", r)]
    rk = lane_rank(r)
    if rk == 4:
        return (rk, "", tuple(reversed(nums)))
    return (rk, re.sub(r"\[.*$", "", r), tuple(nums))


def lane_label(r):
    m = re.match(r"PMCA_RED\[(\d+)\]", r)
    if m:
        return f"PMCA {m[1]}"
    m = re.match(r"ACIMTile\[(\d+),(\d+)\]", r)
    if m:
        return f"ACIM {m[1]}" if m[2] == "0" else f"ACIM {m[1]},{m[2]}"
    return r


TOL = 6e-4   # ms; some start times are printed with 3 decimals, so ignore
             # overlaps smaller than that rounding error


def assign_tracks(ops):
    """Greedy interval packing per lane; returns number of tracks used."""
    ends = []
    for o in sorted(ops, key=lambda o: (o["s"], -o["d"])):
        e = o["s"] + o["d"]
        for t, te in enumerate(ends):
            if o["s"] >= te - TOL:
                ends[t] = e
                o["trk"] = t
                break
        else:
            o["trk"] = len(ends)
            ends.append(e)
    return max(1, len(ends))


# ------------------------------------------------------------------ style
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
TXT = "#191919"
COL2 = 7.16
# colours taken from trace_timeline_viewer.html's palette
CATS = [("stem", "conv1 (stem)", "#8a6fd1"), ("conv_a", "conv_a", "#2f7ed8"),
        ("conv_b", "conv_b", "#1fa4a4"), ("conv_c", "conv_c", "#4a9b4f"),
        ("proj", "proj (shortcut)", "#e0912f"), ("lora", "LoRA", "#c2549c"),
        ("res", "Residual add", "#17202a"), ("other", "Other op", "#7b8794")]
COL = {k: c for k, _, c in CATS}
B1_TINT = 0.55


def colour(o):
    c = to_rgb(COL.get(o["cat"], COL["other"]))
    if len(BLOCKS) > 1 and o["blk"] == BLOCKS[1]:
        c = tuple(x + (1 - x) * B1_TINT for x in c)
    return c


# ------------------------------------------------------------------ figure
def main():
    global BLOCKS
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--results", default=os.path.dirname(os.path.dirname(here)),
                    help="folder with the run_summary_*.txt logs (default: two folders up)")
    ap.add_argument("--out", default=here, help="output folder")
    ap.add_argument("--blocks", default="0",
                    help="comma-separated blocks to show, e.g. 0 or 0,1 (default 0)")
    ap.add_argument("--name", default="resnet_trace_timeline", help="output file stem")
    a = ap.parse_args()
    BLOCKS = tuple(int(b) for b in a.blocks.split(","))

    def f(model):
        return os.path.join(a.results,
                            f"run_summary_{model}_1_latency_opt_intra_layer_parall_inter_block_chunk.txt")

    rows = ["ResNet18", "ResNet50"]
    cols = [("", ""), ("LoRA", " + LoRA")]
    data = {(r, c): [o for o in parse(f(r + c)) if o["blk"] in BLOCKS]
            for r in rows for c, _ in cols}

    nlanes = {r: len({o["res"] for c, _ in cols for o in data[r, c]}) for r in rows}
    fig, axs = plt.subplots(
        2, 2, figsize=(COL2, 1.1 + 0.145 * sum(nlanes.values())), sharey="row", sharex=True,
        gridspec_kw=dict(height_ratios=[nlanes[r] for r in rows], hspace=0.42, wspace=0.06))

    for ri, r in enumerate(rows):
        lanes = sorted({o["res"] for c, _ in cols for o in data[r, c]}, key=lane_key)
        li = {l: i for i, l in enumerate(lanes)}
        n_special = sum(lane_rank(l) < 4 for l in lanes)
        # one time range for all four panels, so every panel has the same scale
        allops = [o for v in data.values() for o in v]
        xmin = min(o["s"] for o in allops)
        xmax = max(o["s"] + o["d"] for o in allops)
        pad = 0.02 * (xmax - xmin)
        for ci, (c, suffix) in enumerate(cols):
            ax = axs[ri, ci]
            ops = data[r, c]
            for i in range(0, len(lanes), 2):
                ax.axhspan(i - 0.5, i + 0.5, color="#f0f3f5", lw=0, zorder=0)
            if 0 < n_special < len(lanes):
                ax.axhline(n_special - 0.5, color="#b9c1c8", lw=0.6, zorder=1)
            H = 0.74
            for lane in lanes:
                lops = [o for o in ops if o["res"] == lane]
                if not lops:
                    continue
                nt = assign_tracks(lops)
                h = H / nt
                for o in lops:
                    y = li[lane] - H / 2 + h * (o["trk"] + 0.5)
                    ax.barh(y, max(o["d"], 1e-9), left=o["s"], height=h * 0.92,
                            color=colour(o), lw=0,
                            zorder=2 + (len(BLOCKS) > 1 and o["blk"] == BLOCKS[0]))
            info = {b: (min(o["s"] for o in ops if o["blk"] == b),
                        max(o["s"] + o["d"] for o in ops if o["blk"] == b)) for b in BLOCKS}
            for b in BLOCKS:
                s = info[b][0]
                ax.axvline(s, color="#5d6b78", lw=0.5, ls=(0, (2, 2)), zorder=4)
                ax.text(s, 1.0, f" b{b}", transform=ax.get_xaxis_transform(),
                        ha="left", va="bottom", fontsize=6.8, color=TXT)
            end = info[BLOCKS[-1]][1]
            ax.axvline(end, color="#c4441a", lw=0.7, zorder=4)
            ax.text(end, 1.0, f"{end:.2f} ms ", transform=ax.get_xaxis_transform(),
                    ha="right", va="bottom", fontsize=6.8, color="#c4441a")
            ax.set_xlim(xmin - pad, xmax + pad)
            ax.set_ylim(len(lanes) - 0.5, -0.5)
            ax.set_yticks(range(len(lanes)))
            ax.set_yticklabels([lane_label(l) for l in lanes])
            for t, l in zip(ax.get_yticklabels(), lanes):
                t.set_color(TXT if lane_rank(l) < 4 else "#5d6b78")
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=2)
            ax.set_xlabel("Time (ms)")
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_title(f"({'abcd'[2*ri+ci]}) {r}{suffix}", pad=11)

    used = {o["cat"] for v in data.values() for o in v}
    h = [Patch(color=c, label=l) for k, l, c in CATS if k in used]
    if len(BLOCKS) > 1:
        grey = to_rgb("#5d6b78")
        h += [Patch(color=grey, label=f"block b{BLOCKS[0]}"),
              Patch(color=tuple(x + (1 - x) * B1_TINT for x in grey),
                    label=f"block b{BLOCKS[1]} (lighter)")]
    top = 1 - 0.55 / fig.get_figheight()
    fig.subplots_adjust(top=top)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=min(len(h), 7), frameon=False, handlelength=1.2, columnspacing=1.2)

    os.makedirs(a.out, exist_ok=True)
    name = a.name if BLOCKS == (0,) else a.name + "_" + "_".join(f"b{b}" for b in BLOCKS)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight")
    print("wrote", os.path.join(a.out, name + ".{pdf,png}"))


if __name__ == "__main__":
    main()
