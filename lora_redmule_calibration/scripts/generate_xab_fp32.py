"""Generate FP32 versions of the XAB LoRA microbenchmarks, for the Siracusa_w_redmule platform.

The int8 XAB models (MatMul + RequantShift) are typed int8 by Deeploy and fused into requantized
matmuls, so they never reach RedMulE. These versions use plain float32 MatMul + Add with non-integer
values, which RedmulePlatform binds to its MatMul_fp32_fp32_fp32_Redmule kernel.

Per projection (same structure as XAB):
    A:     lora_down = lora_in @ W_down          (M, d_in) x (d_in, r)  -> (M, r)
    B:     lora_up   = lora_down @ W_up          (M, r)    x (r, d_out) -> (M, d_out)
    merge: lora_out  = analog_base + lora_up     (M, d_out)

Tensors are 2D (no batch dim). Weights are initializers; inputs.npz holds only the graph inputs,
in graph-input order, because generateNetwork.py pairs them positionally.

Usage: python generate_xab_fp32.py [output_dir]   (default: ../build/models)
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

RANK = 8
SEED = 0
OPSET = 19
IR_VERSION = 9


def lora_nodes(prefix, x, base, d_in, d_out, rng, out_name, fused=False):
    """Nodes and initializers for one projection: A, B and the merge Add.
    fused=True writes B + merge as one Gemm(lora_down, W_up, C=analog_base), which RedMulE
    computes as Z = X*W + Y with Y = C, so the merge happens inside the accelerator."""
    w_down = (rng.standard_normal((d_in, RANK)) / np.sqrt(d_in)).astype(np.float32)
    w_up = (rng.standard_normal((RANK, d_out)) / np.sqrt(RANK)).astype(np.float32)
    names = {k: f"{prefix}{k}" for k in ("lora_down.weight", "lora_up.weight", "lora_down", "lora_up")}
    nodes = [
        helper.make_node("MatMul", [x, names["lora_down.weight"]], [names["lora_down"]], name=f"{prefix}lora_down")
    ]
    if fused:
        nodes.append(
            helper.make_node("Gemm", [names["lora_down"], names["lora_up.weight"], base], [out_name],
                             name=f"{prefix}lora_up_merge", alpha=1.0, beta=1.0, transA=0, transB=0))
    else:
        nodes += [
            helper.make_node("MatMul", [names["lora_down"], names["lora_up.weight"]], [names["lora_up"]],
                             name=f"{prefix}lora_up"),
            helper.make_node("Add", [base, names["lora_up"]], [out_name], name=f"{prefix}lora_merge"),
        ]
    inits = [numpy_helper.from_array(w_down, names["lora_down.weight"]),
             numpy_helper.from_array(w_up, names["lora_up.weight"])]
    weights = {names["lora_down.weight"]: w_down, names["lora_up.weight"]: w_up}
    return nodes, inits, weights


def reference(inputs, projections, weights):
    outs = {}
    for prefix, x, base, out in projections:
        down = inputs[x] @ weights[f"{prefix}lora_down.weight"]
        up = down @ weights[f"{prefix}lora_up.weight"]
        outs[out] = (inputs[base] + up).astype(np.float32)
    return outs


def build(name, M, input_specs, projection_specs, out_dir, rng, fused=False):
    """input_specs: [(name, cols)], projection_specs: [(prefix, x, base, d_in, d_out, out_name)]."""
    nodes, inits, weights, outputs = [], [], {}, []
    for prefix, x, base, d_in, d_out, out in projection_specs:
        n, i, w = lora_nodes(prefix, x, base, d_in, d_out, rng, out, fused)
        nodes += n
        inits += i
        weights.update(w)
        outputs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [M, d_out]))
    graph_inputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [M, c]) for n, c in input_specs]
    graph = helper.make_graph(nodes, name, graph_inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = IR_VERSION
    # Deeploy does no shape inference itself: every intermediate tensor needs a value_info shape.
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    known = {v.name for v in (*model.graph.input, *model.graph.output, *model.graph.value_info)}
    missing = [o for n in model.graph.node for o in n.output if o not in known]
    assert not missing, f"tensors without shape: {missing}"

    inputs = {n: rng.standard_normal((M, c)).astype(np.float32) for n, c in input_specs}
    outs = reference(inputs, [(p, x, b, o) for p, x, b, _, _, o in projection_specs], weights)

    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    onnx.save(model, os.path.join(d, "network.onnx"))
    np.savez(os.path.join(d, "inputs.npz"), **inputs)  # keyword order == graph-input order
    np.savez(os.path.join(d, "outputs.npz"), **{o.name: outs[o.name] for o in outputs})
    print(f"wrote {d}: inputs {[(n, (M, c)) for n, c in input_specs]}, outputs {list(outs)}")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "models")
    # XAB_FP32*: MatMul, MatMul, Add.  XAB_FP32G*: MatMul, then Gemm with C = analog_base (fused merge).
    # The same seed is used for both, so the two variants have identical weights and data.
    for tag, fused in (("FP32", False), ("FP32G", True)):
        rng = np.random.default_rng(SEED)

        # Single projection, M = 64 rows, like XAB_<d_in>x8x8x<d_out>
        for d_in, d_out in ((128, 128), (512, 128), (128, 512)):
            build(f"XAB_{tag}_{d_in}x{RANK}x{RANK}x{d_out}", 64,
                  [("lora_in", d_in), ("analog_base", d_out)],
                  [("", "lora_in", "analog_base", d_in, d_out, "lora_out")], out_dir, rng, fused)

        # Full block like XAB: Q, K, V and attention-output projections of one MobileBERT block, M = 16
        build(f"XAB_{tag}", 16,
              [("analog_qk_bottleneck", 128), ("analog_q", 128), ("analog_k", 128), ("analog_v_in", 512),
               ("analog_v", 128), ("attn_ctx", 128), ("analog_proj", 128)],
              [("b0.fc3_q.", "analog_qk_bottleneck", "analog_q", 128, 128, "q_out"),
               ("b0.fc4_k.", "analog_qk_bottleneck", "analog_k", 128, 128, "k_out"),
               ("b0.fc5_v.", "analog_v_in", "analog_v", 512, 128, "v_out"),
               ("b0.fc6_attn_out.", "attn_ctx", "analog_proj", 128, 128, "attn_out")], out_dir, rng, fused)


if __name__ == "__main__":
    main()
