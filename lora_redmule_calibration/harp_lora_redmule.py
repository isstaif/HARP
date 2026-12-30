"""Calibrated HARP latency model for one LoRA projection on RedMulE (Siracusa cluster), fitted to Deeploy.

The LoRA branch (A: d_in -> r, B: r -> d_out, merge into the analog layer's output) is costed as

    T_cal = alpha * [ HARP_GEMM(M, d_in -> r')  +  HARP_GEMM(M, r' -> d_out) ]  +  beta * M * (d_in + 2 * d_out)
    with  r' = max(r, r_min)

  HARP_GEMM   HARP's own PMCA/RedMulE GEMM latency predictor (nodes.cost_models.CostModel.PMCA_cost), with HARP's
              TCDM splitting, on the faster of PMCA_RED and PMCA, in cycles.
  alpha       scales HARP's FP16 RedMulE predictor to the FP32 RedMulE kernels Deeploy runs.
  r_min = 12  RedMulE's compute-array height: below it the array is partly idle and cost stops falling with rank.
  beta        cycles per FP32 element of the input, the analog output (analog_base) and the LoRA output moved
              between L2 and L1; HARP's GEMM cost has no data-movement term.
  merge       no separate term: in the fused form RedMulE adds analog_base itself (Z = X*W + Y).

Fitted values are in data/calibration.json (see README.md for how they were obtained and their limits).
Valid range: d_in < 1000. Wider inputs (ResNet 3x3 convs) need extra tiling in Deeploy that this model does not
capture yet; for them `in_range` is False and the prediction is a lower bound.

Usage from HARP's root:
    from lora_redmule_calibration.harp_lora_redmule import lora_latency
    lora_latency(M=128, d_in=128, d_out=128, r=8)   # -> dict with cycles and ms

or from the command line (HARP's environment):
    python lora_redmule_calibration/harp_lora_redmule.py 128 128 128 8
"""
import json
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

DEFAULT_CALIBRATION = os.path.join(HERE, "data", "calibration.json")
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


def lora_latency(M, d_in, d_out, r, calibration=DEFAULT_CALIBRATION):
    """Calibrated latency of one fused LoRA projection (rows M, d_in -> r -> d_out) on RedMulE.

    Returns a dict: total_cycles, compute_cycles, data_cycles, total_ms, original_harp_cycles, in_range.
    """
    cal = json.load(open(calibration)) if isinstance(calibration, str) else calibration
    r_eff = max(r, cal["r_min"])
    compute = cal["alpha"] * (gemm_cycles(M, d_in, r_eff) + gemm_cycles(M, r_eff, d_out))
    data = cal["beta"] * M * (d_in + 2 * d_out)
    total = compute + data
    return {
        "total_cycles": total,
        "compute_cycles": compute,
        "data_cycles": data,
        "total_ms": total * CLOCK_MS,
        "original_harp_cycles": original_harp_cycles(M, d_in, d_out, r),
        "in_range": d_in < cal["d_in_max"],
    }


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: harp_lora_redmule.py M d_in d_out r")
    M, d_in, d_out, r = map(int, sys.argv[1:])
    res = lora_latency(M, d_in, d_out, r)
    print(f"LoRA projection M={M}, {d_in} -> {r} -> {d_out}")
    print(f"  calibrated: {res['total_cycles']:,.0f} cycles ({res['total_ms'] * 1e3:.1f} us) = "
          f"compute {res['compute_cycles']:,.0f} + data movement {res['data_cycles']:,.0f}")
    print(f"  original HARP: {res['original_harp_cycles']:,.0f} cycles")
    if not res["in_range"]:
        print("  note: d_in >= 1000 is outside the fitted range; the calibrated value is a lower bound")
