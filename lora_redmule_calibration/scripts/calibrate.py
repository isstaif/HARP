"""Calibrated HARP model for fused LoRA on RedMulE (Deeploy, FP32), fitted to measured totals.

    T_cal = alpha * [HARP_gemm(M, d_in -> r') + HARP_gemm(M, r' -> d_out)]  +  beta * M * (d_in + 2 * d_out)
    with r' = max(r, 12)

  - alpha scales HARP's own RedMulE GEMM predictor (FP16 model) to what Deeploy measures in FP32.
  - r' pads the rank to the RedMulE array height (12): below it the array is partly idle, so cost stops
    falling with rank.
  - beta is the cost per FP32 element of the input, analog_base and output moved between L2 and L1
    (HARP's PMCA GEMM model has no data-movement term). 1/beta * 4 B is the effective bandwidth.
  - No merge term: in the fused form RedMulE adds analog_base itself (Z = X*W + Y).

Valid range: inputs narrow enough for Deeploy's RedMulE tiler (d_in < 1000). Wider inputs (ResNet 3x3 convs,
d_in >= 1152) force extra tiling because the tiler never splits the inner dimension; they are reported but
flagged as outside the fitted range.

Usage:
    python calibrate.py fit results.csv harp_predictions.csv calibration.json
    python calibrate.py apply harp_predictions.csv calibration.json harp_calibrated.csv
"""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from sweep_points import SAMPLE_1, name  # noqa: E402

FIT_SET = {name(*p) for p in SAMPLE_1}  # fit on the first sample only; other points are held out

R_MIN = 12
D_IN_MAX = 1000  # fitted range


def features(row):
    return [float(row[f"harp_A_r{R_MIN}"]) + float(row[f"harp_B_r{R_MIN}"]), float(row["io_elems"])]


def in_range(row):
    return int(row["d_in"]) < D_IN_MAX


def fit(results_csv, harp_csv, out_json):
    harp = {h["model"]: h for h in csv.DictReader(open(harp_csv))}
    rows = [r for r in csv.DictReader(open(results_csv))
            if r["status"] == "pass" and in_range(r) and r["model"] in FIT_SET]
    X = np.array([features(harp[r["model"]]) for r in rows])
    T = np.array([float(r["deeploy_total"]) for r in rows])
    coef, *_ = np.linalg.lstsq(X, T, rcond=None)
    err = (X @ coef - T) / T
    loo = []
    for i in range(len(T)):
        m = np.arange(len(T)) != i
        ci, *_ = np.linalg.lstsq(X[m], T[m], rcond=None)
        loo.append((X[i] @ ci - T[i]) / T[i])
    loo = np.abs(loo)
    cal = {
        "alpha": float(coef[0]),
        "beta": float(coef[1]),
        "r_min": R_MIN,
        "d_in_max": D_IN_MAX,
        "fitted_on": f"{results_csv} (first sample only: {len(FIT_SET)} points, in-range subset)",
        "n_points": len(T),
        "fit_mape": float(np.mean(np.abs(err))),
        "fit_max_abs_err": float(np.max(np.abs(err))),
        "loo_mape": float(np.mean(loo)),
        "loo_max_abs_err": float(np.max(loo)),
        "effective_bandwidth_B_per_cycle": float(4 / coef[1]),
    }
    json.dump(cal, open(out_json, "w"), indent=2)
    print(json.dumps(cal, indent=2))


def apply(harp_csv, cal_json, out_csv):
    cal = json.load(open(cal_json))
    rows = list(csv.DictReader(open(harp_csv)))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "harp_cal_total", "harp_cal_compute", "harp_cal_data", "harp_cal_in_range"])
        for h in rows:
            comp, io = features(h)
            w.writerow([h["model"], round(cal["alpha"] * comp + cal["beta"] * io), round(cal["alpha"] * comp),
                        round(cal["beta"] * io), int(in_range(h))])
    print(f"wrote {out_csv} ({len(rows)} points)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit(*sys.argv[2:5])
    elif cmd == "apply":
        apply(*sys.argv[2:5])
    else:
        raise SystemExit(__doc__)
