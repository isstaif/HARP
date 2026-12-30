"""FP16 on RedMulE: Deeploy measurements vs HARP (original, and calibrated for FP16). FP16 data only.

Covers the 44 sample points (SAMPLE = SAMPLE_1 + SAMPLE_2 in sweep_points.py). The comparison with the FP32
measurements is a separate script, compare_precisions.py.

Inputs:
  <logdir>                     run_xab_tests.sh logs of the FP16 runs (XAB_H_*.log, no profiling)
  <tiles_fp16.txt>             Deeploy's per-layer L1 tile counts of the FP16 runs (run_fp16_sample.sh)
  data/harp_predictions.csv    HARP's prediction (FP16 RedMulE predictor) and the calibration features
Outputs:
  data/results_fp16_sample.csv per point: FP16 total and tile counts, HARP original, FP16-calibrated predictions
  data/tiles_fp16_sample.txt   copy of the FP16 tile counts
  data/calibration_fp16.json   FP16 calibration (form in harp_lora_redmule.py, "tile_model": "deeploy"), in stages:
                                 1. alpha, beta on SAMPLE_1 points with d_in < 1000 (SAMPLE_2 narrow points held out);
                                    beta covers inputs, outputs and the LoRA weights
                                 2. gamma (per extra L1 tile of A) and gamma_x (input reloaded per column tile) on all
                                    points with alpha, beta fixed, minimising RELATIVE error; Deeploy's tiling of A
                                    from deeploy_tiles_A (checked against Deeploy's tile counts)
                               The previous form's fit is recorded under "previous_form" for comparison.
  data/fig_fp16.pdf/png        rank sweeps (MobileBERT, CCT); predicted vs measured; measured / calibrated vs
                               L1 tiles; rank sweeps of the five wide-input ResNet18/34 shapes

Usage (HARP's environment, from this folder):
  python scripts/compare_fp16.py <logdir> <tiles_fp16.txt>   or without arguments to redo fit and figure from the CSV
"""
import csv
import glob
import json
import math
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from sweep_points import SAMPLE, SAMPLE_1, name  # noqa: E402
from harp_lora_redmule import deeploy_tiles_A  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
R_MIN = 12
D_IN_FIT = 1000
ELEM_BYTES = 2
L1_BYTES, L1_FRACTION = 128000, 0.5  # tile estimate: fewest tiles that fit half of L1 with d_in unsplit
OUT_CSV = os.path.join(DATA, "results_fp16_sample.csv")
TILES_COPY = os.path.join(DATA, "tiles_fp16_sample.txt")
FIT_SET_1 = {name(*p) for p in SAMPLE_1}
# The wide-input ResNet18/34 shapes (3x3 convs), measured at ranks 2, 8, 16, 64 (SAMPLE_2)
RESNET_PANELS = [(16, 2304, 512), (16, 4608, 512), (64, 1152, 256), (64, 2304, 256), (256, 1152, 128)]


def name16(M, d_in, d_out, r):
    return f"XAB_H_M{M}_{d_in}x{r}x{r}x{d_out}"


def estimate_tiles_A(M, d_in, r, l1_bytes=L1_BYTES, fraction=L1_FRACTION, elem_bytes=ELEM_BYTES):
    """Same estimate as harp_lora_redmule.estimate_tiles_A, for FP16 elements."""
    budget = l1_bytes / elem_bytes * fraction
    best = None
    for o in range(1, r + 1):
        free = budget - d_in * o
        if free <= 0:
            break
        m = min(int(free // (d_in + o)), M)
        if m >= 1:
            t = math.ceil(M / m) * math.ceil(r / o)
            best = t if best is None else min(best, t)
    return best if best is not None else math.ceil(d_in * r / budget) * M


def read_logs(logdir):
    out = {}
    for f in glob.glob(os.path.join(logdir, "XAB_H_*.log")):
        t = ANSI.sub("", open(f, errors="replace").read())
        rt = re.search(r"^Runtime: (\d+)", t, re.M)
        er = re.search(r"Errors: (\d+) out of (\d+)", t)
        bad = re.findall(r"^Expected:\s*(\S+)\s+Actual:\s*(\S+)\s+Diff:\s*\S+ at Index\s+(\d+)", t, re.M)
        out[os.path.basename(f)[:-4]] = {
            "total": int(rt.group(1)) if rt else None,
            "errors": f"{er.group(1)}/{er.group(2)}" if er else "",
            "mismatch": ";".join(f"idx{i}: exp {e} act {a}" for e, a, i in bad),
        }
    return out


def read_tiles(path):
    out = {}
    for line in open(path):
        m = re.match(r"(\S+) TILING_CODEGEN_L1_(\S+)_numTiles\[\d+\] = \{([^}]*)\}", line.strip())
        if m:
            model, layer, vals = m.groups()
            key = "A" if layer.endswith("lora_down") else "B" if layer.endswith("lora_up_merge") else layer
            out.setdefault(model, {})[key] = int(vals.split(",")[-1])
    return out


def build_csv(logdir, tiles_path):
    harp = {h["model"]: h for h in csv.DictReader(open(os.path.join(DATA, "harp_predictions.csv")))}
    logs = read_logs(logdir)
    tiles = read_tiles(tiles_path)
    if os.path.abspath(tiles_path) != os.path.abspath(TILES_COPY):
        shutil.copy(tiles_path, TILES_COPY)
    rows = []
    for p in SAMPLE:
        m16, key = name16(*p), name(*p)  # key: the point's name in harp_predictions.csv
        if m16 not in logs:
            continue
        rows.append({
            "model": m16, "point": key, "M": p[0], "d_in": p[1], "d_out": p[2], "rank": p[3],
            "sample": "1" if key in FIT_SET_1 else "2",
            "deeploy_total": logs[m16]["total"] or "",
            "tiles_A": tiles.get(m16, {}).get("A", ""), "tiles_B": tiles.get(m16, {}).get("B", ""),
            "harp_total": harp[key]["harp_total"],
            "errors": logs[m16]["errors"], "mismatch": logs[m16]["mismatch"],
        })
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_CSV} ({len(rows)} points)")


def feats(h):
    return [float(h[f"harp_A_r{R_MIN}"]) + float(h[f"harp_B_r{R_MIN}"]), float(h["io_elems"])]


def mape(p, y):
    return float(np.mean(np.abs(p - y) / y))


def weighted_fit(X, target, w):
    """Least squares on relative error (weights w = 1 / measured^2) with leave-one-out errors."""
    sw = np.sqrt(w)
    c = np.linalg.lstsq(X * sw[:, None], target * sw, rcond=None)[0]
    loo = []
    for i in range(len(target)):
        k = np.arange(len(target)) != i
        ci = np.linalg.lstsq(X[k] * sw[k, None], target[k] * sw[k], rcond=None)[0]
        loo.append(abs(X[i] @ ci - target[i]))
    return c, np.array(loo)


def fit_and_apply():
    harp = {h["model"]: h for h in csv.DictReader(open(os.path.join(DATA, "harp_predictions.csv")))}
    rows = [r for r in csv.DictReader(open(OUT_CSV)) if r["deeploy_total"]]
    y = np.array([float(r["deeploy_total"]) for r in rows])
    F = np.array([feats(harp[r["point"]]) for r in rows])
    M, d_in, d_out, rk = (np.array([int(r[k]) for r in rows]) for k in ("M", "d_in", "d_out", "rank"))
    s1 = np.array([r["sample"] == "1" for r in rows])
    fit1 = s1 & (d_in < D_IN_FIT)
    held = (~s1) & (d_in < D_IN_FIT)
    wide = d_in >= D_IN_FIT
    w = 1 / y ** 2
    p_orig = np.array([float(r["harp_total"]) for r in rows])
    t_dep = np.array([float(r["tiles_A"]) for r in rows])

    # Deeploy's tiling of A, emulated (reproduces Deeploy's count at every point)
    shapes = [deeploy_tiles_A(int(a), int(b), int(c), ELEM_BYTES, L1_BYTES) for a, b, c in zip(M, d_in, rk)]
    t_emu = np.array([sh[0] for sh in shapes], float)
    col_tiles = np.ceil(rk / np.array([sh[2] for sh in shapes]))
    assert (t_emu == t_dep).all(), "tiler emulation differs from Deeploy's tile counts"

    # stage 1: alpha, beta on SAMPLE_1 narrow points; data = inputs, outputs and the LoRA weights
    X1 = np.c_[F[:, 0], F[:, 1] + d_in * rk + rk * d_out]
    (alpha, beta), *_ = np.linalg.lstsq(X1[fit1], y[fit1], rcond=None)
    loo1 = [abs(X1[fit1][i] @ np.linalg.lstsq(np.delete(X1[fit1], i, 0), np.delete(y[fit1], i), rcond=None)[0]
                - y[fit1][i]) / y[fit1][i] for i in range(int(fit1.sum()))]
    base = X1 @ np.array([alpha, beta])

    # stage 2: gamma (per extra tile) and gamma_x (input reloaded per column tile), all points, relative error
    X2 = np.c_[(t_emu - 1) * d_in, (col_tiles - 1) * M * d_in]
    (gamma, gamma_x), loo_abs = weighted_fit(X2, y - base, w)
    p = base + X2 @ np.array([gamma, gamma_x])
    loo = loo_abs / y

    # the previous form (FP16 calibration before tile emulation), for comparison: two-term base, gamma on the
    # half-L1 tile estimate
    (a0, b0), *_ = np.linalg.lstsq(F[fit1], y[fit1], rcond=None)
    base0 = F @ np.array([a0, b0])
    t_est = np.array([estimate_tiles_A(int(a), int(b), int(c)) for a, b, c in zip(M, d_in, rk)])
    x0 = (t_est - 1) * d_in
    g0 = float(np.sum(w * x0 * (y - base0)) / np.sum(w * x0 ** 2))
    p0 = base0 + g0 * x0

    for r, pe, te, ct in zip(rows, p, t_emu, col_tiles):
        r["tiles_A_model"] = int(te)
        r["col_tiles_A_model"] = int(ct)
        r["harp_cal_total"] = round(pe)
    for r in rows:
        for k in ("tiles_A_est", "harp_cal_total_deeploy_tiles"):
            r.pop(k, None)
    added = ["tiles_A_model", "col_tiles_A_model", "harp_cal_total"]
    with open(OUT_CSV, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k not in added] + added)
        wr.writeheader()
        wr.writerows(rows)

    e, e0 = np.abs(p - y) / y, np.abs(p0 - y) / y
    cal = {
        "precision": "fp16", "tile_model": "deeploy",
        "form": "alpha*GEMM(r') + beta*[M(d_in+2 d_out) + d_in r + r d_out] + gamma*(tiles_A-1) d_in"
                " + gamma_x*(col_tiles_A-1) M d_in",
        "alpha": float(alpha), "beta": float(beta), "gamma": float(gamma), "gamma_x": float(gamma_x),
        "r_min": R_MIN, "elem_bytes": ELEM_BYTES, "l1_bytes": L1_BYTES,
        "effective_bandwidth_B_per_cycle": float(ELEM_BYTES / beta),
        "stage1_points": int(fit1.sum()), "all_points": len(rows),
        "stage1_mape": mape(base[fit1], y[fit1]),
        "stage1_max_err": float(np.max(np.abs(base[fit1] - y[fit1]) / y[fit1])),
        "stage1_loo_mape": float(np.mean(loo1)),
        "heldout_narrow_points": int(held.sum()),
        "heldout_narrow_mape_two_terms": mape(base[held], y[held]),
        "heldout_narrow_mape_with_tiling": mape(p[held], y[held]),
        "tiling_fit": "relative error (weights 1/measured^2), all points, alpha and beta fixed",
        "mape_all": float(e.mean()), "max_err_all": float(e.max()), "within_25pct_all": int(np.sum(e < 0.25)),
        "measured_over_model_min": float((y / p).min()), "measured_over_model_max": float((y / p).max()),
        "loo_mape_all": float(loo.mean()), "loo_max_err_all": float(loo.max()),
        "mape_wide_inputs": float(e[wide].mean()), "max_err_wide_inputs": float(e[wide].max()),
        "wide_input_points": int(wide.sum()),
        "tiler_emulation_matches_deeploy": f"{int((t_emu == t_dep).sum())}/{len(rows)}",
        "original_harp_mape_all": mape(p_orig, y),
        "original_harp_mape_stage1_points": mape(p_orig[fit1], y[fit1]),
        "previous_form": {
            "form": "alpha*GEMM(r') + beta*M(d_in+2 d_out) + gamma*(tiles_A-1) d_in, tiles_A estimated (half L1)",
            "alpha": float(a0), "beta": float(b0), "gamma": g0,
            "mape_all": float(e0.mean()), "max_err_all": float(e0.max()),
            "within_25pct_all": int(np.sum(e0 < 0.25)),
            "mape_wide_inputs": float(e0[wide].mean()), "max_err_wide_inputs": float(e0[wide].max()),
        },
        "note": "every FP16 run reports one artifact mismatch at output index 0 (see README_FP16.md)",
    }
    json.dump(cal, open(os.path.join(DATA, "calibration_fp16.json"), "w"), indent=2)
    print(json.dumps(cal, indent=2))
    return rows, cal


def plot(rows, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots 1-3 of the reference palette, fixed order (dataviz references/palette.md)
    C16, CH, CC = "#257de0", "#f47230", "#00b894"
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "axes.linewidth": 0.6, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42})
    LD, LH, LC = "Deeploy FP16 on RedMulE (measured)", "HARP, original (predicted)", "HARP FP16, calibrated (predicted)"
    panels = [((128, 128, 128), "(a) MobileBERT Q/K/O\n128×128→128"),
              ((64, 128, 128), "(b) CCT2/4 (CIFAR)\n64×128→128"),
              ((256, 256, 256), "(c) CCT6/7 (CIFAR)\n256×256→256")]
    fig = plt.figure(figsize=(7.16, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.62, wspace=0.34,
                          left=0.08, right=0.99, top=0.885, bottom=0.355)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for i, (ax, (shape, title)) in enumerate(zip(axes, panels)):
        q = sorted((r for r in rows if (int(r["M"]), int(r["d_in"]), int(r["d_out"])) == shape),
                   key=lambda r: int(r["rank"]))
        rk = [int(r["rank"]) for r in q]
        v = lambda k: np.array([float(r[k]) for r in q]) / 1e3
        d, h, c = v("deeploy_total"), v("harp_total"), v("harp_cal_total")
        ax.plot(rk, h, color=CH, lw=2, marker="s", ms=4.5, mec="white", mew=1, label=LH)
        ax.plot(rk, c, color=CC, lw=1.5, ls=(0, (4, 2)), marker="^", ms=5, mec="white", mew=0.8, label=LC)
        ax.plot(rk, d, color=C16, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=LD, zorder=3)
        ax.text(0.03, 0.97, f"measured ÷ original: {np.max(d / h):.1f}–{np.min(d / h):.2f}×\n"
                f"measured ÷ calibrated: {np.min(d / c):.2f}–{np.max(d / c):.2f}×",
                transform=ax.transAxes, va="top", fontsize=6.2, color=TEXT, linespacing=1.35)
        ax.set_title(title, loc="left", fontsize=7.5, color=TEXT)
        ax.set_xticks([2, 8, 16, 32, 64])
        ax.set_xticks([4], minor=True)
        ax.set_xlim(0, 68)
        ax.set_ylim(0, max(d.max(), h.max(), c.max()) * 1.35)
        ax.set_xlabel("LoRA rank r")
        if i == 0:
            ax.set_ylabel("Latency (k cycles)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    # (d) predicted vs measured, all points
    ax = fig.add_subplot(gs[1, 0:2])
    y = np.array([float(r["deeploy_total"]) for r in rows]) / 1e3
    po = np.array([float(r["harp_total"]) for r in rows]) / 1e3
    pc = np.array([float(r["harp_cal_total"]) for r in rows]) / 1e3
    lo, hi = 1.5, max(y.max(), pc.max()) * 2
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=0.7)
    ax.fill_between([lo, hi], [lo / 1.25, hi / 1.25], [lo * 1.25, hi * 1.25], color=TEXT2, alpha=0.08, lw=0)
    ax.scatter(y, po, s=14, marker="s", color=CH, edgecolor="white", linewidth=0.6, label=LH, zorder=3)
    ax.scatter(y, pc, s=18, marker="^", color=CC, edgecolor="white", linewidth=0.6, label=LC, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured FP16 (k cycles)")
    ax.set_ylabel("Predicted (k cycles)")
    ax.set_title(f"(d) All {len(rows)} points: predicted vs measured", loc="left", fontsize=8, color=TEXT)
    ax.text(0.03, 0.96, f"mean error\noriginal {cal['original_harp_mape_all'] * 100:.0f}%\n"
            f"calibrated {cal['mape_all'] * 100:.0f}%\nband: ±25%", transform=ax.transAxes, va="top",
            fontsize=6.3, color=TEXT, linespacing=1.35)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)

    # (e) measured / calibrated vs Deeploy's FP16 tile count for A
    ax = fig.add_subplot(gs[1, 2])
    t = np.array([float(r["tiles_A"]) for r in rows])
    ax.scatter(t, y / pc, s=16, color=CC, marker="^", edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(1, color=TEXT2, lw=0.7)
    ax.fill_between([0.7, 200], [0.8, 0.8], [1.25, 1.25], color=TEXT2, alpha=0.08, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 200)
    ax.set_ylim(0, 3)
    ax.set_xlabel("Deeploy L1 tiles for A (FP16)")
    ax.set_ylabel("Measured ÷ calibrated")
    ax.set_title("(e) Error vs tiling", loc="left", fontsize=8, color=TEXT)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)

    # (f-j) rank sweeps of the wide-input ResNet18/34 shapes
    gs3 = fig.add_gridspec(1, 5, wspace=0.5, left=0.08, right=0.99, top=0.235, bottom=0.055)
    for i, shape in enumerate(RESNET_PANELS):
        ax = fig.add_subplot(gs3[0, i])
        q = sorted((r for r in rows if (int(r["M"]), int(r["d_in"]), int(r["d_out"])) == shape),
                   key=lambda r: int(r["rank"]))
        rk = [int(r["rank"]) for r in q]
        v = lambda k: np.array([float(r[k]) for r in q]) / 1e3
        d, h, c = v("deeploy_total"), v("harp_total"), v("harp_cal_total")
        ax.plot(rk, h, color=CH, lw=1.6, marker="s", ms=3.5, mec="white", mew=0.8)
        ax.plot(rk, c, color=CC, lw=1.3, ls=(0, (4, 2)), marker="^", ms=4, mec="white", mew=0.7)
        ax.plot(rk, d, color=C16, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.8, zorder=3)
        ax.text(0.04, 0.97, f"÷ orig. {np.min(d / h):.1f}–{np.max(d / h):.1f}×\n"
                f"÷ cal. {np.min(d / c):.2f}–{np.max(d / c):.2f}×",
                transform=ax.transAxes, va="top", fontsize=5.6, color=TEXT, linespacing=1.3)
        ax.set_title(f"({'fghij'[i]}) ResNet18/34\n{shape[0]}×{shape[1]}→{shape[2]}", loc="left", fontsize=7,
                     color=TEXT)
        ax.set_xticks([2, 16, 32, 64])
        ax.set_xlim(0, 68)
        ax.set_ylim(0, max(d.max(), h.max(), c.max()) * 1.4)
        ax.set_xlabel("LoRA rank r", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if i == 0:
            ax.set_ylabel("Latency (k cycles)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    hd, lb = axes[0].get_legend_handles_labels()
    order = [lb.index(x) for x in (LD, LH, LC)]
    fig.legend([hd[i] for i in order], [lb[i] for i in order], loc="upper center", ncol=3, fontsize=7,
               handlelength=2.2, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.962, f"FP16 calibrated HARP = {cal['alpha']:.2f} × HARP GEMM(A, B; r' = max(r, 12)) + "
             f"{cal['beta']:.2f} × [M·(d_in + 2·d_out) + d_in·r + r·d_out]\n+ {cal['gamma']:.2f} × (tiles_A − 1)·d_in"
             f" + {cal['gamma_x']:.2f} × (col_tiles_A − 1)·M·d_in   [cycles]   (tiling of A from Deeploy's tiler, emulated)",
             ha="center", va="top", fontsize=6.0, color=TEXT2, linespacing=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(DATA, f"fig_fp16.{ext}"), dpi=300)
    print("wrote data/fig_fp16.pdf / .png")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        build_csv(sys.argv[1], sys.argv[2])
    rows, cal = fit_and_apply()
    plot(rows, cal)
