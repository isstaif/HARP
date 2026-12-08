#!/usr/bin/env python3
"""
MobileBERT execution timeline of one encoder block (default b0), SEQ vs PAR,
with and without LoRA.

A static, paper-ready rendering of trace_timeline_viewer.html: same trace
parser, same op categories and colours, same lane ordering. Four traces:

    SEQ  = *_latency_opt_nochunk.txt
    PAR  = *_latency_opt_intra_layer_parall_inter_block_chunk.txt
    for MobileBERT and MobileBERTLoRA.

Layout: rows = SEQ / PAR (one time axis shared by all panels),
        columns = base / +LoRA (shared lanes within a row).
With --blocks 0,1, block b1 is drawn as a lighter tint of the same colour so
the overlap of consecutive blocks under pipelining is visible.

Writes mobilebert_trace_timeline.pdf and .png (b0); other block sets get a
suffix, e.g. mobilebert_trace_timeline_b0_b1.

Usage:
    python plot_mobilebert_trace_timeline.py                # block b0, logs two folders up (results/)
    python plot_mobilebert_trace_timeline.py --blocks 0,1   # blocks b0 and b1
    python plot_mobilebert_trace_timeline.py --results ~/HARP/results --out ~/HARP/results/paper_figures/final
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
# (identical regexes and rules to trace_timeline_viewer.html)
RE_S = re.compile(r"^Scheduled\s+(residual\s+)?(\S+)\s+on\s+([^\s/]+)/(\S+)\s+@\s*([\d.eE+-]+)\s+dur=([\d.eE+-]+)")
RE_L = re.compile(r"^\[LINK\]\s+transfer\s+(\S+)\s+on\s+([^\s/]+)/(\S+)\s+@\s*([\d.eE+-]+)\s*ms,\s*dur=([\d.eE+-]+)")


def category(name, link):
    if link:
        return "link"
    n = name.lower()
    if "lora" in n:
        return "lora"
    if n.startswith("emb"):
        return "emb"
    if n.startswith("att"):
        return "att"
    if n.startswith("residual") or n.startswith("res_"):
        return "res"
    m = re.match(r"^fc(\d+)", n)
    if m:
        k = int(m.group(1))
        if k in (1, 2, 5):
            return "qkv"
        if k in (3, 4):
            return "kq"
        if k == 6:
            return "proj"
        return "ffn"
    return "other"


def block_of(name):
    m = re.search(r"_b(\d+)", name.split("->")[-1])
    return int(m.group(1)) if m else -1


def parse(path):
    raw, resid = [], []
    with open(path) as f:
        for line in f:
            m = RE_S.match(line)
            if m:
                o = dict(name=m[2], res=m[4], s=float(m[5]), d=float(m[6]), link=False)
                (resid if m[1] else raw).append(o)
                continue
            m = RE_L.match(line)
            if m:
                raw.append(dict(name=m[1], res=m[3], s=float(m[4]), d=float(m[5]), link=True))
    names = {o["name"] for o in raw}
    raw += [r for r in resid if r["name"] + "_chunk0" not in names]
    for o in raw:
        o["cat"] = category(o["name"], o["link"])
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
    if rk == 4:   # tiles: by row then column (viewer sorts last index first)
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
# op-type colours copied from trace_timeline_viewer.html (light theme)
CATS = [("emb", "Embedding", "#8a6fd1"), ("qkv", "fc1/fc2/fc5 (QKV)", "#2f7ed8"),
        ("kq", "fc3/fc4", "#1fa4a4"), ("att", "Attention", "#d9534f"),
        ("lora", "LoRA", "#c2549c"), ("proj", "fc6 (out proj)", "#e0912f"),
        ("ffn", "fc7–fc15 (FFN)", "#4a9b4f"), ("res", "Residual", "#17202a"),
        ("other", "Other op", "#7b8794")]
COL = {k: c for k, _, c in CATS}
B1_TINT = 0.55   # how far b1 is blended toward white


def colour(o):
    c = to_rgb(COL.get(o["cat"], COL["other"]))
    if len(BLOCKS) > 1 and o["blk"] == BLOCKS[1]:
        c = tuple(x + (1 - x) * B1_TINT for x in c)
    return c


# ------------------------------------------------------------------ figure
def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--results", default=os.path.dirname(os.path.dirname(here)),
                    help="folder with the run_summary_*.txt logs (default: two folders up)")
    ap.add_argument("--out", default=here, help="output folder")
    ap.add_argument("--blocks", default="0",
                    help="comma-separated blocks to show, e.g. 0 or 0,1 (default 0)")
    ap.add_argument("--name", default="mobilebert_trace_timeline", help="output file stem")
    a = ap.parse_args()
    global BLOCKS
    BLOCKS = tuple(int(b) for b in a.blocks.split(","))

    def f(model, mode):
        tag = "nochunk" if mode == "SEQ" else "intra_layer_parall_inter_block_chunk"
        return os.path.join(a.results, f"run_summary_{model}_128_latency_opt_{tag}.txt")

    rows = ["SEQ", "PAR"]
    cols = [("MobileBERT", "MobileBERT"), ("MobileBERTLoRA", "MobileBERT + LoRA")]
    data = {}
    for r in rows:
        for m, _ in cols:
            ops = [o for o in parse(f(m, r)) if not o["link"] and o["blk"] in BLOCKS]
            data[r, m] = ops

    nlanes = {r: len({o["res"] for m, _ in cols for o in data[r, m]}) for r in rows}
    fig, axs = plt.subplots(
        2, 2, figsize=(COL2, 4.6), sharey="row", sharex=True,
        gridspec_kw=dict(height_ratios=[nlanes["SEQ"], nlanes["PAR"]],
                         hspace=0.55, wspace=0.06))

    for ri, r in enumerate(rows):
        lanes = sorted({o["res"] for m, _ in cols for o in data[r, m]}, key=lane_key)
        li = {l: i for i, l in enumerate(lanes)}
        n_special = sum(lane_rank(l) < 4 for l in lanes)
        # one time range for all four panels, so every panel has the same scale
        xmax = max(o["s"] + o["d"] for v in data.values() for o in v)
        xmin = min(o["s"] for v in data.values() for o in v)
        pad = 0.02 * (xmax - xmin)
        for ci, (m, title) in enumerate(cols):
            ax = axs[ri, ci]
            ops = data[r, m]
            # alternating lane shading, as in the viewer
            for i in range(0, len(lanes), 2):
                ax.axhspan(i - 0.5, i + 0.5, color="#f0f3f5", lw=0, zorder=0)
            ax.axhline(n_special - 0.5, color="#b9c1c8", lw=0.6, zorder=1)
            # draw b1 first so b0 sits on top where they share a lane
            for b in reversed(BLOCKS):
                sel = [o for o in ops if o["blk"] == b]
                for o in sel:
                    y = li[o["res"]]
                    ax.barh(y, max(o["d"], 1e-9), left=o["s"], height=0.74,
                            color=colour(o), lw=0, zorder=2 + (b == BLOCKS[0]))
            # block start / end markers
            info = {}
            for b in BLOCKS:
                bo = [o for o in ops if o["blk"] == b]
                info[b] = (min(o["s"] for o in bo), max(o["s"] + o["d"] for o in bo))
            last_lbl = -1e9
            for b in BLOCKS:
                s = info[b][0]
                ax.axvline(s, color="#5d6b78", lw=0.5, ls=(0, (2, 2)), zorder=4)
                # keep block labels from running into each other on a shared axis
                lx = max(s, last_lbl + 0.055 * (xmax - xmin))
                ax.text(lx, 1.0, f" b{b}", transform=ax.get_xaxis_transform(),
                        ha="left", va="bottom", fontsize=6.8, color=TXT)
                last_lbl = lx
            end = info[BLOCKS[-1]][1]
            ax.axvline(end, color="#c4441a", lw=0.7, zorder=4)
            ax.text(end, 1.0, f"{end:.2f} ms ", transform=ax.get_xaxis_transform(),
                    ha="left" if end - xmin < 0.3 * (xmax - xmin) else "right",
                    va="bottom", fontsize=6.8, color="#c4441a")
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
            ax.set_title(f"({'abcd'[2*ri+ci]}) {r} – {title}", pad=11)

    # legend: op types present + block shading key
    used = {o["cat"] for v in data.values() for o in v}
    h = [Patch(color=c, label=l) for k, l, c in CATS if k in used]
    grey = to_rgb("#5d6b78")
    if len(BLOCKS) > 1:
        h += [Patch(color=grey, label=f"block b{BLOCKS[0]}"),
              Patch(color=tuple(x + (1 - x) * B1_TINT for x in grey), label=f"block b{BLOCKS[1]} (lighter)")]
    fig.subplots_adjust(top=0.84)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5 if len(h) > 8 else 4,
               frameon=False, handlelength=1.2, columnspacing=1.2)

    os.makedirs(a.out, exist_ok=True)
    name = a.name if BLOCKS == (0,) else a.name + "_" + "_".join(f"b{b}" for b in BLOCKS)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight")
    print("wrote", os.path.join(a.out, name + ".{pdf,png}"))


if __name__ == "__main__":
    main()
