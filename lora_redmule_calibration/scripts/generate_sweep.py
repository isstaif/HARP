"""Write the fused FP32 LoRA models for the design-space sweep (default into ../build/models).

Each point (M, d_in, d_out, r) becomes <out_dir>/XAB_SW_M<M>_<d_in>x<r>x<r>x<d_out> with one projection:
    A:           lora_down = lora_in @ W_down                  MatMul (M, d_in) x (d_in, r)
    B + merge:   lora_out  = lora_down @ W_up + analog_base    Gemm   (M, r) x (r, d_out) + C
which is the fused form that runs best on RedMulE (no separate Add, no output zeroing for B).

Usage: python scripts/generate_sweep.py [all|sample] [out_dir]     (needs onnx and numpy; default: all, ../build/models)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import generate_xab_fp32 as gen  # noqa: E402
from sweep_points import ALL, SAMPLE, name  # noqa: E402

SEED = 0


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    points = SAMPLE if which == "sample" else ALL
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "build", "models")
    for M, d_in, d_out, r in points:
        gen.RANK = r  # lora_nodes reads the rank from the module
        rng = np.random.default_rng(SEED)
        gen.build(name(M, d_in, d_out, r), M, [("lora_in", d_in), ("analog_base", d_out)],
                  [("", "lora_in", "analog_base", d_in, d_out, "lora_out")], out_dir, rng, fused=True)
    print(f"{len(points)} models written to {out_dir}")


if __name__ == "__main__":
    main()
