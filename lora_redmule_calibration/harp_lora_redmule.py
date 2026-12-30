"""Calibrated HARP latency model for one LoRA projection on RedMulE (Siracusa cluster), fitted to Deeploy.

The LoRA branch (A: d_in -> r, B: r -> d_out, merge into the analog layer's output) is costed as

    T_cal = alpha * [ HARP_GEMM(M, d_in -> r')  +  HARP_GEMM(M, r' -> d_out) ]
          + beta  * M * (d_in + 2 * d_out)
          + gamma * (tiles_A - 1) * d_in
    with  r' = max(r, r_min)

  HARP_GEMM   HARP's own PMCA/RedMulE GEMM latency predictor (nodes.cost_models.CostModel.PMCA_cost), with HARP's
              TCDM splitting, on the faster of PMCA_RED and PMCA, in cycles.
  alpha       scales HARP's FP16 RedMulE predictor to the FP32 RedMulE kernels Deeploy runs.
  r_min = 12  RedMulE's compute-array height: below it the array is partly idle and cost stops falling with rank.
  beta        cycles per FP32 element of the input, the analog output (analog_base) and the LoRA output moved
              between L2 and L1; HARP's GEMM cost has no data-movement term.
  merge       no separate term: in the fused form RedMulE adds analog_base itself (Z = X*W + Y).
  gamma       cycles per extra L1 tile of A per input channel: Deeploy's RedMulE tiler never splits the inner
              dimension d_in, so wide inputs (ResNet 3x3 convs) and high ranks are cut into many tiles.
  tiles_A     estimated with estimate_tiles_A (fewest tiles that fit half of L1 with d_in unsplit), or pass
              Deeploy's own count (from the generated Network.c) when known.

Fitted values are in data/calibration.json for FP32 (the precision of TrainDeeploy's RedMulE kernels) and in
data/calibration_fp16.json for FP16 (with the FP16 RedMulE path from deeploy/setup_fp16_redmule.sh; tiles_A is then
estimated for 2-byte elements). See README.md for how the values were obtained and their limits.

Usage from HARP's root:
    from lora_redmule_calibration.harp_lora_redmule import lora_latency
    lora_latency(M=128, d_in=128, d_out=128, r=8)                    # FP32 (default) -> dict with cycles and ms
    lora_latency(M=128, d_in=128, d_out=128, r=8, precision="fp16")  # FP16

or from the command line (HARP's environment):
    python lora_redmule_calibration/harp_lora_redmule.py 128 128 128 8 [fp32|fp16]
"""
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
HARP_ROOT = os.environ.get("HARP_DIR", os.path.dirname(HERE))
if HARP_ROOT not in sys.path:
    sys.path.insert(0, HARP_ROOT)

from models.model_trial import Layer  # noqa: E402
from nodes.accelerator_config import PMCA_RED_TILE_CONFIG as _RED  # noqa: E402
from nodes.cost_models import CostModel, MemoryEstimator  # noqa: E402
from utils.memory_split import LayerSplitter  # noqa: E402

CALIBRATIONS = {
    "fp32": os.path.join(HERE, "data", "calibration.json"),
    "fp16": os.path.join(HERE, "data", "calibration_fp16.json"),
}
DEFAULT_CALIBRATION = CALIBRATIONS["fp32"]
CLOCK_MS = _RED["clock"]  # HARP clock: ms per cycle (2 ns)


def layer_cycles(layer):
    """HARP's latency for a digital layer, split to fit the TCDM like HARP's scheduler, in cycles."""
    subs = [layer]
    if MemoryEstimator.estimate_memory_kb(layer) > _RED["tcdm_capacity"]:
        subs = LayerSplitter.split_sublayer_to_fit_tcdm(layer, _RED["tcdm_capacity"])
    total = 0.0
    for s in subs:
        total += min(CostModel.PMCA_cost(s, gemm_fast=True), CostModel.PMCA_cost(s, gemm_fast=False))
    return total / CLOCK_MS


def gemm_cycles(M, k, n):
    """HARP's latency for an (M, k) x (k, n) GEMM, in cycles."""
    return layer_cycles(Layer("lora_gemm", "gemm", (M, k), (M, n)))


def original_harp_cycles(M, d_in, d_out, r):
    """HARP's current LoRA cost (A and B as GEMMs, merge as an elementwise sum), in cycles."""
    merge = layer_cycles(Layer("lora_merge", "LoRAresidual", (M, d_out), (M, d_out)))
    return gemm_cycles(M, d_in, r) + gemm_cycles(M, r, d_out) + merge


def estimate_tiles_A(M, d_in, r, l1_bytes=128000, fraction=0.5, elem_bytes=4):
    """Fewest L1 tiles for A = (M, d_in) x (d_in, r) with d_in never split, as Deeploy's RedMulE tiler does:
    a tile of m rows and o rank columns needs m*d_in + d_in*o + m*o elements (elem_bytes each) within fraction * L1."""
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


def lora_latency(M, d_in, d_out, r, calibration=None, tiles_A=None, precision="fp32"):
    """Calibrated latency of one fused LoRA projection (rows M, d_in -> r -> d_out) on RedMulE.

    precision: "fp32" or "fp16"; selects the calibration file unless `calibration` is given.
    tiles_A: Deeploy's L1 tile count for A if known; estimated otherwise.
    Returns a dict: total_cycles, compute_cycles, data_cycles, tiling_cycles, tiles_A, total_ms,
    original_harp_cycles, precision, tiling_modelled.
    """
    if calibration is None:
        calibration = CALIBRATIONS[precision]
    cal = json.load(open(calibration)) if isinstance(calibration, str) else calibration
    elem_bytes = cal.get("elem_bytes", 4)
    r_eff = max(r, cal["r_min"])
    if tiles_A is None:
        tiles_A = estimate_tiles_A(M, d_in, r, cal.get("l1_bytes", 128000), cal.get("l1_fraction", 0.5), elem_bytes)
    compute = cal["alpha"] * (gemm_cycles(M, d_in, r_eff) + gemm_cycles(M, r_eff, d_out))
    data = cal["beta"] * M * (d_in + 2 * d_out)
    gamma = cal.get("gamma")
    tiling = (gamma or 0.0) * (tiles_A - 1) * d_in
    total = compute + data + tiling
    return {
        "total_cycles": total,
        "compute_cycles": compute,
        "data_cycles": data,
        "tiling_cycles": tiling,
        "tiles_A": tiles_A,
        "total_ms": total * CLOCK_MS,
        "original_harp_cycles": original_harp_cycles(M, d_in, d_out, r),
        "precision": cal.get("precision", "fp32"),
        "tiling_modelled": gamma is not None,
    }


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        raise SystemExit("usage: harp_lora_redmule.py M d_in d_out r [fp32|fp16]")
    M, d_in, d_out, r = map(int, sys.argv[1:5])
    prec = sys.argv[5] if len(sys.argv) == 6 else "fp32"
    res = lora_latency(M, d_in, d_out, r, precision=prec)
    print(f"LoRA projection M={M}, {d_in} -> {r} -> {d_out} ({prec})")
    print(f"  calibrated: {res['total_cycles']:,.0f} cycles ({res['total_ms'] * 1e3:.1f} us) = "
          f"compute {res['compute_cycles']:,.0f} + data movement {res['data_cycles']:,.0f}"
          f" + tiling {res['tiling_cycles']:,.0f} ({res['tiles_A']} tiles for A)")
    if not res["tiling_modelled"]:
        print("  note: no tiling term in this calibration; shapes needing many tiles for A are underestimated")
    print(f"  original HARP: {res['original_harp_cycles']:,.0f} cycles")
