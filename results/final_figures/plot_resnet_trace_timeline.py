#!/usr/bin/env python3
"""
ResNet execution timeline of one residual block (default b0) for two ResNets
(default ResNet18 / ResNet34), with and without LoRA (all PAR mapping).

A static, paper-ready rendering in the style of trace_timeline_viewer.html
(same trace-line regexes, residual de-duplication, lane ordering and palette),
extended for ResNet traces:
  * an op scheduled on several tiles ("on Chip0/ACIMTile[1,0],Chip0/ACIMTile[2,0]")
    is drawn on every tile it occupies (the viewer shows that as one combined lane);
  * ResNet op categories (conv_a / conv_b / conv_c / proj / residual / LoRA);
  * ops that overlap on the same lane are drawn on stacked sub-rows so none is hidden.
"Scheduled layer split ..._fit_rN" lines are ignored, exactly as in the viewer
(their parent ..._splitN op already covers them).

Layout: rows = the two models (one time axis shared by all panels),
        columns = base / +LoRA (shared lanes within a row).

Writes resnet_trace_timeline.pdf and .png (default models, b0); other models or
block sets get a suffix, e.g. resnet_trace_timeline_ResNet18_ResNet50_b0_b1.

--full draws the whole inference instead: one panel per model/variant on a shared
time axis, analog tiles merged into one lane per 3D tier, a strip marking the
four ResNet stages and their blocks, and the number of tiles used in each tier
(side panel). Writes resnet_trace_timeline_full.

Warns if the traces were scheduled with different numbers of PMCA_RED units.

Usage:
    python plot_resnet_trace_timeline.py               # ResNet18 vs ResNet34, block b0
    python plot_resnet_trace_timeline.py --models ResNet18 ResNet50
    python plot_resnet_trace_timeline.py --full        # whole inference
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
SUPPORTED = ["ResNet18", "ResNet34", "ResNet50"]
DEFAULT_MODELS = ["ResNet18", "ResNet34"]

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


def pmca_units(path):
    """Number of PMCA_RED units the scheduler was given, or None if not logged."""
    with open(path) as f:
        m = re.search(r"Using (\d+) PMCA_RED\b", f.read())
    return int(m[1]) if m else None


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


# ------------------------------------------------------------------ whole inference
C_ANALOG, C_POOL = "#f2c230", "#7b8794"      # analog colour as in the energy breakdown figure
C_STAGE = ["#dfe5ea", "#b9c4cd", "#8b9aa7", "#5d6b78"]


def stages(ops):
    """[[block, ...], ...]: a new stage starts at each later block with a channel change.

    Basic-block nets (ResNet18/34) have a proj shortcut there; ResNet50 also has
    one in b0, which simply starts stage 1."""
    proj = {o["blk"] for o in ops if o["cat"] == "proj"}
    out = []
    for b in sorted({o["blk"] for o in ops if o["blk"] >= 0}):
        if not out or b in proj:
            out.append([])
        out[-1].append(b)
    return out


N_TIERS, N_POS = 8, 16                       # ACIM stack: 16 tile positions x 8 tiers = 128 tiles


def tier_of(res):
    m = re.match(r"ACIMTile\[\d+,(\d+)\]", res)          # ACIMTile[position,tier]
    return int(m[1]) if m else None


def draw_full(traces, out, name):
    """traces: [(title, ops), ...], drawn top to bottom."""
    pmcas = sorted({o["res"] for _, ops in traces for o in ops if lane_rank(o["res"]) == 1}, key=lane_key)
    first_p = 1 + N_TIERS                    # lanes: stage strip, tiers, PMCAs
    n = first_p + len(pmcas)
    xmax = max(o["s"] + o["d"] for _, ops in traces for o in ops)
    row, gap, top, bottom = 0.112 * n, 0.33, 0.52, 0.42            # inches
    H = top + bottom + len(traces) * row + (len(traces) - 1) * gap
    fig, axs = plt.subplots(len(traces), 2, figsize=(COL2, H), sharex="col", sharey=True,
                            gridspec_kw=dict(width_ratios=[5.6, 1], wspace=0.04, hspace=gap / row))
    fig.subplots_adjust(top=1 - top / H, bottom=bottom / H, left=0.075, right=0.99)
    for i, ((ax, side), (title, ops)) in enumerate(zip(axs, traces)):
        for a in (ax, side):
            for k in range(1, n if a is ax else first_p, 2):
                a.axhspan(k - 0.5, k + 0.5, color="#f0f3f5", lw=0, zorder=0)
        ax.axhline(first_p - 0.5, color="#b9c1c8", lw=0.6, zorder=1)
        for si, blks in enumerate(stages(ops)):
            spans = [(min(o["s"] for o in ops if o["blk"] == b),
                      max(o["s"] + o["d"] for o in ops if o["blk"] == b)) for b in blks]
            for s, e in spans:
                ax.barh(0, e - s, left=s, height=0.9, color=C_STAGE[si], edgecolor="white", lw=0.3)
            s, e = spans[0][0], spans[-1][1]
            frac = (e - s) / xmax                     # full label, block count only, or none
            label = f"Stage {si + 1} (×{len(blks)})" if frac > 0.115 else f"×{len(blks)}" if frac > 0.035 else ""
            if label:
                ax.text((s + e) / 2, 0, label, ha="center", va="center_baseline", fontsize=5.6,
                        color="white" if si > 1 else TXT, zorder=5,
                        bbox=dict(facecolor=C_STAGE[si], edgecolor="none", pad=0.3))
        # one bar per op and tier, however many tiles of that tier it occupies
        analog = {(tier_of(o["res"]), o["s"], o["d"], o["cat"]) for o in ops if tier_of(o["res"]) is not None}
        for t, s, d, cat in analog:
            ax.barh(1 + t, d, left=s, height=0.8, color=COL["res"] if cat == "res" else C_ANALOG, lw=0,
                    snap=False, zorder=3 if cat == "res" else 2)
        for k, lane in enumerate(pmcas, first_p):
            lops = [o for o in ops if o["res"] == lane]
            h = 0.8 / assign_tracks(lops)
            for o in lops:
                ax.barh(k - 0.4 + h * (o["trk"] + 0.5), o["d"], left=o["s"], height=h,
                        color=COL["lora"] if o["cat"] == "lora" else C_POOL, lw=0, snap=False, zorder=2)
        end = max(o["s"] + o["d"] for o in ops)
        ax.axvline(end, color="#c4441a", lw=0.8, zorder=4)
        ax.text(end, 1.0, f"{end:.2f} ms", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                fontsize=7, color="#c4441a")
        ax.set_title(f"({'abcd'[i]}) {title}", loc="left", pad=3)
        ax.set_xlim(0, xmax * 1.01)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n), ["Stage"] + [f"Tier {t}" for t in range(N_TIERS)] + [lane_label(l) for l in pmcas],
                      fontsize=5.8)

        # side panel: distinct tiles used in each tier
        tiles = {o["res"] for o in ops if tier_of(o["res"]) is not None}
        used = [sum(tier_of(l) == t for l in tiles) for t in range(N_TIERS)]
        side.barh(range(1, first_p), [N_POS] * N_TIERS, height=0.8, facecolor="none", edgecolor="#c3cbd2", lw=0.4)
        side.barh(range(1, first_p), used, height=0.8, color=C_ANALOG, lw=0)
        for t, u in enumerate(used):
            if u:
                side.text(u - 0.4 if u > 4 else u + 0.4, 1 + t, str(u), ha="right" if u > 4 else "left",
                          va="center_baseline", fontsize=5.4, color=TXT)
        side.set_title(f"{sum(used)} tiles, {sum(u > 0 for u in used)} tiers", fontsize=7, pad=3)
        side.set_xlim(0, N_POS * 1.03)
        side.set_xticks([0, 8, 16])
        side.spines["bottom"].set_bounds(0, N_POS)
        for a in (ax, side):
            a.tick_params(axis="y", length=0, pad=2)
            a.spines["left"].set_visible(False)
            a.tick_params(axis="x", labelbottom=i == len(traces) - 1)
    axs[-1, 0].set_xlabel("Time (ms)")
    axs[-1, 1].set_xlabel("Tiles used per tier")
    h = [Patch(color=c, label=f"Stage {k + 1}") for k, c in enumerate(C_STAGE)]
    h += [Patch(color=C_ANALOG, label="Conv / FC (analog)"), Patch(color=COL["lora"], label="LoRA (PMCA)"),
          Patch(color=COL["res"], label="Residual add")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=7, frameon=False,
               handlelength=1.1, columnspacing=1.0, handletextpad=0.5)
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    print("wrote", os.path.join(out, name + ".{pdf,png}"))


# ------------------------------------------------------------------ block figure
def main():
    global BLOCKS
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--results", default=os.path.dirname(here),
                    help="folder with the run_summary_*.txt logs (default: one folder up)")
    ap.add_argument("--out", default=here, help="output folder")
    ap.add_argument("--blocks", default="0",
                    help="comma-separated blocks to show, e.g. 0 or 0,1 (default 0)")
    ap.add_argument("--name", default="resnet_trace_timeline", help="output file stem")
    ap.add_argument("--full", action="store_true",
                    help="draw the whole inference instead of selected blocks")
    ap.add_argument("--models", nargs=2, choices=SUPPORTED, default=DEFAULT_MODELS,
                    metavar=("MODEL_A", "MODEL_B"),
                    help=f"two models to compare, from {', '.join(SUPPORTED)} "
                         f"(default: {' '.join(DEFAULT_MODELS)})")
    a = ap.parse_args()
    if a.models[0] == a.models[1]:
        ap.error("--models needs two different models")
    a.results, a.out = os.path.expanduser(a.results), os.path.expanduser(a.out)
    BLOCKS = tuple(int(b) for b in a.blocks.split(","))

    def f(model):
        return os.path.join(a.results,
                            f"run_summary_{model}_1_latency_opt_intra_layer_parall_inter_block_chunk.txt")

    rows = a.models
    cols = [("", ""), ("LoRA", " + LoRA")]
    everything = {(r, c): parse(f(r + c)) for r in rows for c, _ in cols}
    data = {(r, c): [o for o in everything[r, c] if o["blk"] in BLOCKS]
            for r in rows for c, _ in cols}

    units = {r + c: pmca_units(f(r + c)) for r in rows for c, _ in cols}
    if len(set(units.values())) > 1:
        print("WARNING: traces use different numbers of PMCA_RED units:",
              ", ".join(f"{k}={v}" for k, v in units.items()))

    if a.full:
        suffix = "" if rows == DEFAULT_MODELS else "_" + "_".join(rows)
        draw_full([(r + t, everything[r, c]) for r in rows for c, t in cols], a.out, a.name + suffix + "_full")
        return

    nlanes = {r: len({o["res"] for c, _ in cols for o in data[r, c]}) for r in rows}
    fig, axs = plt.subplots(
        2, 2, figsize=(COL2, 1.1 + 0.145 * sum(nlanes.values())), sharey="row", sharex=True,
        gridspec_kw=dict(height_ratios=[nlanes[r] for r in rows], wspace=0.06))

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
    # fixed gap between the rows (inches), so labels fit whatever the lane count
    top, bottom, gap = 1 - 0.55 / fig.get_figheight(), fig.subplotpars.bottom, 0.656
    row_h = ((top - bottom) * fig.get_figheight() - gap) / 2
    fig.subplots_adjust(top=top)
    axs[0, 0].get_gridspec().update(hspace=gap / row_h)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=min(len(h), 7), frameon=False, handlelength=1.2, columnspacing=1.2)

    os.makedirs(a.out, exist_ok=True)
    name = a.name
    if rows != DEFAULT_MODELS:
        name += "_" + "_".join(rows)
    if BLOCKS != (0,):
        name += "_" + "_".join(f"b{b}" for b in BLOCKS)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), bbox_inches="tight")
    print("wrote", os.path.join(a.out, name + ".{pdf,png}"))


if __name__ == "__main__":
    main()
