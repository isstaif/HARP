"""Validate that HARP's LoRA graph and the ONNX graph Deeploy ran describe the same computation, for every
design-space point.

HARP side: the LoRA branch exactly as HARP builds it for MobileBERT/CCT/ResNet (models.model_trial._add_lora):
    src -> A  "gemm"          (M, d_in) -> (M, r)
           B  "gemm"          (M, r)    -> (M, d_out)
           merge "LoRAresidual" (base output, B output) -> (M, d_out)
Deeploy side: the fused ONNX model it compiled (scripts/generate_sweep.py):
    lora_in -> MatMul(W_down: d_in x r) -> Gemm(W_up: r x d_out, C = analog_base, alpha = beta = 1) -> lora_out

Checks per point (all must hold):
  structure  one-to-one mapping A <-> MatMul, B + merge <-> Gemm(C), with the same edges
             (input -> A, A -> B, analog output -> merge)
  shapes     every tensor shape agrees (input, both weights, intermediate, analog output, result)
  work       HARP's MACs / element ops equal the ONNX graph's (A: M*d_in*r, B: M*r*d_out, merge: M*d_out)
  data       the elements HARP's calibrated model charges for data movement, M*(d_in + 2*d_out), equal the
             ONNX graph's input + output elements
  numerics   HARP's semantics, base + (x @ W_down) @ W_up, computed with the ONNX model's own weights,
             matches the reference output Deeploy checked against and onnxruntime (max abs error < 1e-4)
  identity   the ONNX file and the npz contents hash to the same values as the files Deeploy ran
             (data/models_manifest.csv, written by --manifest from Deeploy's copies), when that manifest is present
  coverage   the shape occurs in HARP's real model graphs (data/harp_lora_space.json)

Writes data/graph_validation.csv (one row per point) and data/graph_pairs.json (both graphs per point, used by
plot_graphs.py). Needs onnx, onnxruntime, numpy and networkx (no other HARP dependencies).

Usage: python scripts/validate_graphs.py [models_dir]     (default: ../build/models, made by generate_sweep.py)
       python scripts/validate_graphs.py --manifest <dir with the models Deeploy ran>
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
HARP_ROOT = os.environ.get("HARP_DIR", os.path.dirname(ROOT))
sys.path.insert(0, HERE)
sys.path.insert(0, HARP_ROOT)

from models.model_trial import Layer, Model, _add_lora  # noqa: E402  (HARP's own graph builder)
from sweep_points import ALL, SHAPES, name  # noqa: E402

TOL = 1e-4


def harp_graph(M, d_in, d_out, r):
    """The LoRA branch as HARP builds it, attached to an analog base layer, as plain dicts."""
    model = Model("lora_check")
    src = Layer("src", "embedding", (M,), (d_in,))
    base = Layer("fc_base", "fc", (d_in,), (d_out,))
    model.add_layer(src, [])
    model.add_layer(base, [src.name])
    out = _add_lora(model, base, src.name, d_in, d_out, r, rows=M)
    nodes = {}
    for n, data in model.graph.nodes(data=True):
        L = data["layer"]
        nodes[n] = {"type": L.type, "in": list(L.input_shape), "out": list(L.output_shape),
                    "preds": sorted(model.graph.predecessors(n))}
    return nodes, out


def onnx_graph(path):
    m = onnx.load(path)
    shapes = {}
    for v in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    for k, v in inits.items():
        shapes[k] = list(v.shape)
    nodes = [{"op": n.op_type, "name": n.name, "inputs": list(n.input), "outputs": list(n.output),
              "attrs": {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}} for n in m.graph.node]
    return m, nodes, shapes, inits


def md5(path):
    """Content hash: the ONNX file's bytes; for .npz the array names, dtypes, shapes and data (np.savez stores
    zip timestamps, so the file bytes differ between otherwise identical saves)."""
    h = hashlib.md5()
    if path.endswith(".npz"):
        z = np.load(path)
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(f"{k}|{a.dtype}|{a.shape}|".encode())
            h.update(a.tobytes())
    else:
        h.update(open(path, "rb").read())
    return h.hexdigest()


def check(M, d_in, d_out, r, models_dir, manifest, coverage):
    mname = name(M, d_in, d_out, r)
    d = os.path.join(models_dir, mname)
    res = {"model": mname, "M": M, "d_in": d_in, "d_out": d_out, "rank": r}
    hn, hout = harp_graph(M, d_in, d_out, r)
    A, B, G = hn["fc_base_loraA"], hn["fc_base_loraB"], hn["fc_base_lora"]
    m, on, osh, inits = onnx_graph(os.path.join(d, "network.onnx"))
    mm = [n for n in on if n["op"] == "MatMul"]
    gm = [n for n in on if n["op"] == "Gemm"]

    # structure: A <-> MatMul, B + merge <-> Gemm(C = analog_base), same edges
    ok = (len(on) == 2 and len(mm) == 1 and len(gm) == 1
          and A["type"] == "gemm" and B["type"] == "gemm" and G["type"] == "LoRAresidual"
          and A["preds"] == ["src"] and B["preds"] == ["fc_base_loraA"]
          and sorted(G["preds"]) == ["fc_base", "fc_base_loraB"] and hout == "fc_base_lora")
    if ok:
        mm, gm = mm[0], gm[0]
        ok = (mm["inputs"][0] == "lora_in" and gm["inputs"][0] == mm["outputs"][0]
              and gm["inputs"][2] == "analog_base" and gm["outputs"][0] == "lora_out"
              and gm["attrs"].get("alpha", 1.0) == 1.0 and gm["attrs"].get("beta", 1.0) == 1.0
              and gm["attrs"].get("transA", 0) == 0 and gm["attrs"].get("transB", 0) == 0)
    res["structure"] = int(ok)

    # shapes
    if ok:
        Wd, Wu = osh[mm["inputs"][1]], osh[gm["inputs"][1]]
        res["shapes"] = int(
            A["in"] == [M, d_in] == osh["lora_in"] and A["out"] == [M, r] == osh[mm["outputs"][0]]
            and Wd == [d_in, r] and B["in"] == [M, r] and Wu == [r, d_out] and B["out"] == [M, d_out]
            and G["in"] == [M, d_out] == osh["analog_base"] and G["out"] == [M, d_out] == osh["lora_out"])
    else:
        res["shapes"] = 0

    # work: MACs and element ops
    harp_work = (A["in"][0] * A["in"][1] * A["out"][1], B["in"][0] * B["in"][1] * B["out"][1], G["out"][0] * G["out"][1])
    onnx_work = ((osh["lora_in"][0] * Wd[0] * Wd[1], osh[mm["outputs"][0]][0] * Wu[0] * Wu[1],
                  osh["lora_out"][0] * osh["lora_out"][1]) if ok else None)
    res["harp_MACs_A_B_merge"] = "/".join(map(str, harp_work))
    res["work"] = int(onnx_work is not None and harp_work == onnx_work)

    # data movement term
    io_onnx = sum(int(np.prod(osh[v.name])) for v in list(m.graph.input) + list(m.graph.output))
    res["io_elems"] = M * (d_in + 2 * d_out)
    res["data"] = int(io_onnx == M * (d_in + 2 * d_out))

    # numerics: HARP semantics with the ONNX weights vs reference output and onnxruntime
    try:
        inp = np.load(os.path.join(d, "inputs.npz"))
        ref = np.load(os.path.join(d, "outputs.npz"))["lora_out"]
        x, base = inp["lora_in"].astype(np.float64), inp["analog_base"].astype(np.float64)
        harp_out = base + (x @ inits[mm["inputs"][1]].astype(np.float64)) @ inits[gm["inputs"][1]].astype(np.float64)
        import onnxruntime as ort
        sess = ort.InferenceSession(os.path.join(d, "network.onnx"), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"lora_in": inp["lora_in"], "analog_base": inp["analog_base"]})[0]
        e_ref, e_ort = float(np.abs(harp_out - ref).max()), float(np.abs(harp_out - ort_out).max())
        res["max_err_vs_reference"], res["max_err_vs_onnxruntime"] = e_ref, e_ort
        res["numerics"] = int(e_ref < TOL and e_ort < TOL)
    except Exception as ex:  # noqa: BLE001
        res["numerics"] = 0
        res["error"] = str(ex)

    # identity with the files Deeploy ran
    if manifest:
        want = manifest.get(mname)
        got = {f: md5(os.path.join(d, f)) for f in ("network.onnx", "inputs.npz", "outputs.npz")}
        res["identity"] = int(want is not None and all(want[f] == got[f] for f in got))
    else:
        res["identity"] = ""

    # coverage in HARP's real model graphs
    res["shape_label"] = SHAPES[(M, d_in, d_out)]
    res["harp_models_using_shape"] = ";".join(coverage.get((M, d_in, d_out), []))
    res["coverage"] = int(bool(coverage.get((M, d_in, d_out))))

    keys = ["structure", "shapes", "work", "data", "numerics", "coverage"] + (["identity"] if manifest else [])
    res["all_checks"] = int(all(res[k] == 1 for k in keys))
    pair = {"harp": hn, "onnx": on, "onnx_shapes": {k: v for k, v in osh.items()}}
    return res, pair


def write_manifest(models_dir):
    """Record the content hashes of the models Deeploy ran (run on the directory Deeploy used)."""
    out = os.path.join(DATA, "models_manifest.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "network.onnx", "inputs.npz", "outputs.npz"])
        n = 0
        for p in ALL:
            d = os.path.join(models_dir, name(*p))
            if os.path.isfile(os.path.join(d, "network.onnx")):
                w.writerow([name(*p)] + [md5(os.path.join(d, x)) for x in ("network.onnx", "inputs.npz", "outputs.npz")])
                n += 1
    print(f"wrote {out} ({n} models from {models_dir})")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--manifest":
        return write_manifest(sys.argv[2])
    models_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "models")
    man_path = os.path.join(DATA, "models_manifest.csv")
    manifest = {r["model"]: r for r in csv.DictReader(open(man_path))} if os.path.isfile(man_path) else {}
    coverage = {}
    space = json.load(open(os.path.join(DATA, "harp_lora_space.json")))
    for model_cfg, shapes in space.items():
        for M, a, b, _count in shapes:
            coverage.setdefault((M, a, b), []).append(model_cfg)

    rows, pairs = [], {}
    for p in ALL:
        if not os.path.isfile(os.path.join(models_dir, name(*p), "network.onnx")):
            continue
        r, pair = check(*p, models_dir, manifest, coverage)
        rows.append(r)
        pairs[r["model"]] = pair
    if not rows:
        raise SystemExit(f"no models found in {models_dir}; run scripts/generate_sweep.py first")

    fields = ["model", "shape_label", "M", "d_in", "d_out", "rank", "structure", "shapes", "work", "data",
              "numerics", "identity", "coverage", "all_checks", "harp_MACs_A_B_merge", "io_elems",
              "max_err_vs_reference", "max_err_vs_onnxruntime", "harp_models_using_shape", "error"]
    with open(os.path.join(DATA, "graph_validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    json.dump(pairs, open(os.path.join(DATA, "graph_pairs.json"), "w"), indent=1, default=str)

    print(f"{len(rows)} design-space points checked (models in {models_dir})")
    for k in ["structure", "shapes", "work", "data", "numerics", "coverage"] + (["identity"] if manifest else []):
        print(f"  {k:10s} {sum(r[k] == 1 for r in rows):3d} / {len(rows)} pass")
    print(f"  ALL       {sum(r['all_checks'] for r in rows):3d} / {len(rows)} pass")
    print("  max |HARP semantics - reference| = %.2e" % max(r.get("max_err_vs_reference", np.inf) for r in rows))


if __name__ == "__main__":
    main()
