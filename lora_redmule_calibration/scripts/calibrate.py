"""Calibrated HARP model for fused LoRA on RedMulE (Deeploy, FP32), fitted to measured totals.

    T_cal = alpha * [HARP_gemm(M, d_in -> r') + HARP_gemm(M, r' -> d_out)]      compute (HARP's own predictor)
          + beta  * M * (d_in + 2 * d_out)                                      L2 <-> L1 data movement
          + gamma * (tiles_A - 1) * d_in                                        extra L1 tiles of A
    with r' = max(r, 12)

  - alpha scales HARP's RedMulE GEMM predictor (FP16 model) to what Deeploy measures in FP32.
  - r' pads the rank to the RedMulE array height (12): below it the array is partly idle.
  - beta is the cost per FP32 element of the input, analog_base and output moved between L2 and L1
    (HARP's PMCA GEMM model has no data-movement term). 4 B / beta is the effective bandwidth.
  - No merge term: in the fused form RedMulE adds analog_base itself (Z = X*W + Y).
  - gamma: Deeploy's RedMulE tiler never splits the inner dimension d_in, so wide inputs (ResNet 3x3 convs) and
    high ranks need many L1 tiles for A, each costing time proportional to d_in. tiles_A is estimated without
    Deeploy (estimate_tiles_A: fewest tiles that fit half of L1 with d_in unsplit); Deeploy's own tile count
    can be used instead when it is known.

Fitting is staged so that each term has data that pins it down:
  1. alpha, beta on the first sample's single-tile-ish points (SAMPLE_1, d_in < 1000)
  2. gamma on all passing points, with alpha and beta held fixed
Errors are reported for every point and with leave-one-out for gamma.

Usage:
    python calibrate.py fit results.csv harp_predictions.csv calibration.json
    python calibrate.py apply harp_predictions.csv calibration.json harp_calibrated.csv
"""
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_points import SAMPLE_1, name  # noqa: E402

FIT_SET_1 = {name(*p) for p in SAMPLE_1}  # stage 1 (alpha, beta)
R_MIN = 12
D_IN_STAGE1 = 1000  # stage 1 uses only inputs narrow enough to need few A tiles
L1_BYTES = 128000
L1_FRACTION = 0.5  # share of L1 assumed available to one A tile (input rows + weight slice + output)


def estimate_tiles_A(M, d_in, r, l1_bytes=L1_BYTES, fraction=L1_FRACTION):
    """Fewest tiles for A = (M, d_in) x (d_in, r) with d_in never split: tile (m rows, o rank columns) must fit
    m*d_in + d_in*o + m*o FP32 elements in fraction * L1."""
    budget = l1_bytes / 4 * fraction
    best = None
    for o in range(1, r + 1):
        free = budget - d_in * o
        if free <= 0:
            break
        m = min(int(free // (d_in + o)), M)
        if m < 1:
            continue
        t = math.ceil(M / m) * math.ceil(r / o)
        best = t if best is None else min(best, t)
    return best if best is not None else math.ceil(d_in * r / budget) * M  # nothing fits: one row per tile


def feats(h, tiles_A=None):
    M, d_in, r = int(h["M"]), int(h["d_in"]), int(h["rank"])
    t = tiles_A if tiles_A is not None else estimate_tiles_A(M, d_in, r)
    return (float(h[f"harp_A_r{R_MIN}"]) + float(h[f"harp_B_r{R_MIN}"]),
            float(h["io_elems"]),
            (t - 1) * d_in)


def fit(results_csv, harp_csv, out_json):
    harp = {h["model"]: h for h in csv.DictReader(open(harp_csv))}
    res = [r for r in csv.DictReader(open(results_csv)) if r["status"] == "pass"]
    T = {r["model"]: float(r["deeploy_total"]) for r in res}

    # stage 1: alpha, beta
    s1 = [r["model"] for r in res if r["model"] in FIT_SET_1 and int(r["d_in"]) < D_IN_STAGE1]
    X1 = np.array([feats(harp[m])[:2] for m in s1])
    (alpha, beta), *_ = np.linalg.lstsq(X1, np.array([T[m] for m in s1]), rcond=None)

    # stage 2: gamma on all passing points, alpha and beta fixed
    allm = [r["model"] for r in res]
    F = np.array([feats(harp[m]) for m in allm])
    y = np.array([T[m] for m in allm])
    base = alpha * F[:, 0] + beta * F[:, 1]
    x = F[:, 2]
    gamma = float(x @ (y - base) / (x @ x)) if x @ x > 0 else 0.0
    pred = base + gamma * x
    err = np.abs(pred - y) / y
    loo = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        g = float(x[m] @ (y[m] - base[m]) / (x[m] @ x[m])) if x[m] @ x[m] > 0 else 0.0
        loo.append(abs(base[i] + g * x[i] - y[i]) / y[i])
    loo = np.array(loo)
    held_out = np.array([m not in FIT_SET_1 for m in allm])

    cal = {
        "alpha": float(alpha), "beta": float(beta), "gamma": gamma,
        "r_min": R_MIN, "l1_bytes": L1_BYTES, "l1_fraction": L1_FRACTION,
        "effective_bandwidth_B_per_cycle": float(4 / beta),
        "stage1_points": len(s1), "all_points": len(allm),
        "mape_all": float(err.mean()), "max_err_all": float(err.max()),
        "loo_mape_all": float(loo.mean()), "loo_max_err_all": float(loo.max()),
        "mape_second_sample": float(err[held_out].mean()) if held_out.any() else None,
        "original_harp_mape_all": float(np.mean([abs(float(harp[m]["harp_total"]) - T[m]) / T[m] for m in allm])),
    }
    json.dump(cal, open(out_json, "w"), indent=2)
    print(json.dumps(cal, indent=2))


def apply(harp_csv, cal_json, out_csv):
    cal = json.load(open(cal_json))
    rows = list(csv.DictReader(open(harp_csv)))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "harp_cal_total", "harp_cal_compute", "harp_cal_data", "harp_cal_tiling",
                    "tiles_A_est"])
        for h in rows:
            comp, io, til = feats(h)
            parts = (cal["alpha"] * comp, cal["beta"] * io, cal.get("gamma", 0.0) * til)
            w.writerow([h["model"], round(sum(parts)), *(round(p) for p in parts),
                        estimate_tiles_A(int(h["M"]), int(h["d_in"]), int(h["rank"]))])
    print(f"wrote {out_csv} ({len(rows)} points)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit(*sys.argv[2:5])
    elif cmd == "apply":
        apply(*sys.argv[2:5])
    else:
        raise SystemExit(__doc__)
