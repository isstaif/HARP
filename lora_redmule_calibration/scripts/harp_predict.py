"""HARP's predicted LoRA latency for every sweep point, using HARP's own cost model.

Per point (M, d_in, d_out, r), as HARP builds a LoRA branch (models/model_trial.py, _add_lora):
    A      gemm          (M, d_in) -> (M, r)
    B      gemm          (M, r)    -> (M, d_out)
    merge  LoRAresidual  (M, d_out)
Each is split to fit the TCDM like HARP's scheduler (LayerSplitter) and costed on the faster of
PMCA_RED (RedMulE, gemm_fast=True) and PMCA; split pieces are summed (serial, no parallel units).
Cycles = HARP latency in ms / HARP clock (2 ns per cycle).

Run with HARP's environment:
    python scripts/harp_predict.py [out.csv]        (with HARP's environment; default out: data/harp_predictions.csv)
"""
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
# HARP repository root: this folder is <HARP>/lora_redmule_calibration/scripts
HARP = os.environ.get("HARP_DIR", os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HARP)
sys.path.insert(0, HERE)

from models.model_trial import Layer  # noqa: E402
from nodes.accelerator_config import PMCA_RED_TILE_CONFIG as RED  # noqa: E402
from nodes.cost_models import CostModel, MemoryEstimator  # noqa: E402
from utils.memory_split import LayerSplitter  # noqa: E402

from sweep_points import ALL, SHAPES, family, name  # noqa: E402

CAP_KB = RED["tcdm_capacity"]
R_MIN = 12  # RedMulE compute-array height (gvsoc light_redmule ce_height); smaller ranks leave it partly idle
CLOCK_MS = RED["clock"]


def cost_cycles(layer):
    subs = [layer]
    if MemoryEstimator.estimate_memory_kb(layer) > CAP_KB:
        subs = LayerSplitter.split_sublayer_to_fit_tcdm(layer, CAP_KB)
    total, units = 0.0, set()
    for s in subs:
        red = CostModel.PMCA_cost(s, gemm_fast=True)
        plain = CostModel.PMCA_cost(s, gemm_fast=False)
        total += min(red, plain)
        units.add("PMCA_RED" if red <= plain else "PMCA")
    return total / CLOCK_MS, len(subs), "+".join(sorted(units))


def predict(M, d_in, d_out, r):
    a = cost_cycles(Layer("A", "gemm", (M, d_in), (M, r)))
    b = cost_cycles(Layer("B", "gemm", (M, r), (M, d_out)))
    g = cost_cycles(Layer("G", "LoRAresidual", (M, d_out), (M, d_out)))
    return a, b, g


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "data", "harp_predictions.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "shape_label", "M", "d_in", "d_out", "rank", "harp_A", "harp_B",
                    "harp_merge", "harp_total", "harp_splits_A_B_merge", "harp_units",
                    f"harp_A_r{R_MIN}", f"harp_B_r{R_MIN}", "io_elems"])
        for M, d_in, d_out, r in ALL:
            (a, na, ua), (b, nb, ub), (g, ng, ug) = predict(M, d_in, d_out, r)
            # Inputs of the calibrated model (calibrate.py): A and B costed at the rank padded to the
            # RedMulE array height, and the FP32 elements moved between L2 and L1 (x, analog_base, out).
            re = max(r, R_MIN)
            (a12, _, _), (b12, _, _), _ = predict(M, d_in, d_out, re)
            w.writerow([name(M, d_in, d_out, r), family((M, d_in, d_out)), SHAPES[(M, d_in, d_out)], M, d_in, d_out,
                        r, round(a), round(b), round(g), round(a + b + g), f"{na}/{nb}/{ng}", f"{ua}|{ub}|{ug}",
                        round(a12), round(b12), M * (d_in + 2 * d_out)])
    print(f"wrote {out} ({len(ALL)} points)")


if __name__ == "__main__":
    main()
