"""FP16 versions of the fused LoRA sweep models, for RedMulE's FP16 mode (Deeploy + FP16 patch).

Same graphs as generate_sweep.py (A: MatMul; B + merge: Gemm with C = analog_base), but every weight and input
is exactly representable in FP16, so Deeploy types the network as float16_t and binds the FP16 RedMulE kernels.

Expected outputs reproduce the gvsoc light_redmule FP16 datapath bit for bit (redmule_fp16_gemm below):
  - z starts at Y (zero for A, analog_base for B) and accumulates over the inner dimension in order
  - each step: fp16 -> float, (a * b) + c in FP32, then float -> fp16 by TRUNCATION (the model does not round),
    including the model's handling of values below the FP16 normal range
A plain numpy FP16 matmul is computed too, only as a sanity check of the emulation.

Usage: python scripts/generate_sweep_fp16.py [sample1|sample2|sample|smoke|all] [out_dir]
       (needs onnx and numpy; default: sample1, ../build/models_fp16)
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sweep_points import ALL, SAMPLE, SAMPLE_1, SAMPLE_2  # noqa: E402

SEED = 0
OPSET = 19
IR_VERSION = 9
SMOKE = [(64, 128, 128, 8)]


def name16(M, d_in, d_out, r):
    return f"XAB_H_M{M}_{d_in}x{r}x{r}x{d_out}"


# ---------------- gvsoc light_redmule FP16 emulation ----------------
def fp16_to_float(v):
    v = v.astype(np.uint32)
    sign = (v >> 15) & 1
    e = (v >> 10) & 0x1F
    fexp = np.where(e == 0, 0, e + 127 - 15).astype(np.uint32)
    man = (v & 0x3FF) << 13
    return ((sign << 31) | (fexp << 23) | man).astype(np.uint32).view(np.float32)


def float_to_fp16(f):
    bits = np.asarray(f, dtype=np.float32).view(np.uint32)
    sign = ((bits >> 31) & 1).astype(np.uint32) << 15
    exp = ((bits >> 23) & 0xFF).astype(np.int64) - 127 + 15
    man = (bits & 0x7FFFFF).astype(np.uint32)
    normal = sign | (np.clip(exp, 0, 0x1F).astype(np.uint32) << 10) | (man >> 13)
    shift = np.clip(1 - exp, 0, 31).astype(np.uint32)
    sub = sign | ((man | 0x800000) >> shift)
    out = np.where(exp <= 0, np.where(exp < -10, sign, sub), np.where(exp >= 0x1F, sign | 0x7C00, normal))
    return (out & 0xFFFF).astype(np.uint16)


def redmule_fp16_gemm(x, w, y):
    """x (M,N), w (N,K), y (M,K) as uint16 FP16 bit patterns -> z (M,K)."""
    z = y.copy()
    xf, wf = fp16_to_float(x), fp16_to_float(w)
    for k in range(x.shape[1]):
        prod = (xf[:, k:k + 1] * wf[k:k + 1, :]).astype(np.float32)
        z = float_to_fp16((prod + fp16_to_float(z)).astype(np.float32))
    return z


def to_fp16_bits(a):
    return np.asarray(a, dtype=np.float16).view(np.uint16)


def from_fp16_bits(b):
    return b.view(np.float16).astype(np.float32)


def fp16_data(rng, shape, scale):
    """Positive random values in [0.1, 1] * scale, exactly representable in FP16.

    Positive data keeps every partial sum growing away from zero: the gvsoc model's float -> fp16 conversion
    corrupts values below the FP16 normal range (~6.1e-5), which signed data hits now and then
    (about 1 output in 500 at 64x128->8). With x, w >= 0.1 * scale every product is >= 1.5e-4.
    Simulated timing does not depend on the values."""
    return (rng.uniform(0.1, 1.0, shape) * scale).astype(np.float16)


def build(M, d_in, d_out, r, out_dir, rng):
    nm = name16(M, d_in, d_out, r)
    x = fp16_data(rng, (M, d_in), 1.0)
    base = fp16_data(rng, (M, d_out), 1.0)
    w_down = fp16_data(rng, (d_in, r), 1 / np.sqrt(d_in))
    w_up = fp16_data(rng, (r, d_out), 1 / np.sqrt(r))

    down = redmule_fp16_gemm(to_fp16_bits(x), to_fp16_bits(w_down), np.zeros((M, r), np.uint16))
    out = redmule_fp16_gemm(down, to_fp16_bits(w_up), to_fp16_bits(base))
    ref = from_fp16_bits(out)
    plain = ((x.astype(np.float32) @ w_down.astype(np.float32)).astype(np.float16).astype(np.float32)
             @ w_up.astype(np.float32) + base.astype(np.float32))
    dev = float(np.max(np.abs(ref - plain) / (np.abs(plain) + 1e-2)))

    nodes = [
        helper.make_node("MatMul", ["lora_in", "lora_down.weight"], ["lora_down"], name="lora_down"),
        helper.make_node("Gemm", ["lora_down", "lora_up.weight", "analog_base"], ["lora_out"], name="lora_up_merge",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
    ]
    inits = [numpy_helper.from_array(w_down.astype(np.float32), "lora_down.weight"),
             numpy_helper.from_array(w_up.astype(np.float32), "lora_up.weight")]
    graph = helper.make_graph(nodes, nm, [helper.make_tensor_value_info("lora_in", TensorProto.FLOAT, [M, d_in]),
                                          helper.make_tensor_value_info("analog_base", TensorProto.FLOAT, [M, d_out])],
                              [helper.make_tensor_value_info("lora_out", TensorProto.FLOAT, [M, d_out])],
                              initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = IR_VERSION
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)

    d = os.path.join(out_dir, nm)
    os.makedirs(d, exist_ok=True)
    onnx.save(model, os.path.join(d, "network.onnx"))
    np.savez(os.path.join(d, "inputs.npz"), lora_in=x.astype(np.float32), analog_base=base.astype(np.float32))
    np.savez(os.path.join(d, "outputs.npz"), lora_out=ref.astype(np.float32))
    return nm, dev


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "sample1"
    points = {"smoke": SMOKE, "sample1": SAMPLE_1, "sample2": SAMPLE_2, "sample": SAMPLE, "all": ALL}[which]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "build", "models_fp16")
    for p in points:
        nm, dev = build(*p, out_dir, np.random.default_rng(SEED))
        print(f"wrote {nm}   max relative deviation of the RedMulE-emulated output from a plain FP16 matmul: {dev:.3f}")


if __name__ == "__main__":
    main()
