"""Compare HARP's memory model with Deeploy's memory allocation for the LoRA sweep points.

HARP (run with HARP's environment), per LoRA layer, as HARP's scheduler does it:
  - MemoryEstimator.estimate_memory_kb: local-memory (TCDM) footprint of the whole layer, at HARP's FP16
      A      gemm (M, d_in) -> (M, r)         M*d_in + d_in*r + M*r elements
      B      gemm (M, r) -> (M, d_out)        M*r + r*d_out + M*d_out
      merge  LoRAresidual (M, d_out)          2 * M*d_out
  - LayerSplitter.split_sublayer_to_fit_tcdm: number of pieces so each fits the 128 KB TCDM
Deeploy (from code generation), per network:
  - memory report: L1 and L2 bytes allocated (static + dynamic), capacities 128,000 and 2,000,000 B
  - L1 tile count per layer (A = lora_down, B+merge = lora_up_merge, fused)

Usage (HARP's environment, from this folder):
  python scripts/mem_compare.py data/logs/deeploy_memory_summary.txt     (from deeploy/run_deeploy_memory.sh)
  python scripts/mem_compare.py --logs <logdir> tiles.txt [out.csv]      (older verbose run logs + tiles.txt)
  python scripts/mem_compare.py --fp16 data/logs/deeploy_memory_fp16_summary.txt
                                                     (PRECISION=fp16 run_deeploy_memory.sh: all 84 FP16 models)
Output: data/memory_compare.csv, or data/memory_compare_fp16.csv with --fp16 (default)
The FP16 CSV has the same columns; HARP's pieces are then at HARP's own FP16 sizing and tensors_kb is FP16.
"""
import csv
import glob
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
HARP = os.environ.get("HARP_DIR", os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HARP)
sys.path.insert(0, HERE)

from models.model_trial import Layer  # noqa: E402
from nodes.accelerator_config import PMCA_RED_TILE_CONFIG as RED  # noqa: E402
from nodes.cost_models import MemoryEstimator  # noqa: E402
from utils.memory_split import LayerSplitter  # noqa: E402

from sweep_points import ALL, SHAPES, family, name  # noqa: E402

CAP_KB = RED["tcdm_capacity"]  # 128 KB
ANSI = re.compile(r"\x1b\[[0-9;]*m")
REPORT = re.compile(r"\[Deeploy\]\s+(L[123])\s+([\d,]+)\s+([\d,]+)\s+\(\s*([\d,]+)\s*\+\s*([\d,]+)\)")
TILES = re.compile(r"TILING_CODEGEN_L1_(\S+)_numTiles\[\d+\] = \{([^}]*)\}")


def harp_layer(layer, cap_kb=CAP_KB):
    kb = MemoryEstimator.estimate_memory_kb(layer)
    pieces = len(LayerSplitter.split_sublayer_to_fit_tcdm(layer, cap_kb)) if kb > cap_kb else 1
    return kb, pieces


def harp_pieces_fp32(layer):
    """HARP's split count if its elements were FP32 (as in Deeploy): same estimator, half the capacity."""
    return harp_layer(layer, CAP_KB / 2)[1]


def harp_memory(M, d_in, d_out, r):
    A = Layer("A", "gemm", (M, d_in), (M, r))
    B = Layer("B", "gemm", (M, r), (M, d_out))
    G = Layer("G", "LoRAresidual", (M, d_out), (M, d_out))
    return harp_layer(A), harp_layer(B), harp_layer(G), harp_pieces_fp32(A), harp_pieces_fp32(B)


def num(s):
    return int(s.replace(",", ""))


def parse_block(text):
    """Memory report and tile counts from one model's text (log or summary block)."""
    text = ANSI.sub("", text)
    mem = {}
    for lvl, cap, tot, st, dyn in REPORT.findall(text):
        mem[lvl] = (num(tot), num(st), num(dyn), num(cap))
    tiles = {}
    for layer, vals in TILES.findall(text):
        key = "A" if layer.endswith("lora_down") else "B" if layer.endswith("lora_up_merge") else layer
        tiles[key] = int(vals.split(",")[-1])
    return mem, tiles


def load_summary(path):
    out, cur, buf = {}, None, []
    for line in open(path, errors="replace"):
        m = re.match(r"MODEL (\S+) rc=(\d+)", line)
        if m:
            if cur:
                out[cur] = parse_block("".join(buf))
            cur, buf = m.group(1), []
        else:
            buf.append(line)
    if cur:
        out[cur] = parse_block("".join(buf))
    return out


def load_logs(logdir, tiles_txt):
    out = {}
    for f in glob.glob(os.path.join(logdir, "*.log")):
        model = os.path.basename(f)[:-4]
        mem, _ = parse_block(open(f, errors="replace").read())
        if mem:
            out[model] = (mem, {})
    for line in open(tiles_txt):
        parts = line.split(" ", 1)
        if parts[0] in out:
            _, t = parse_block(parts[1])
            out[parts[0]][1].update(t)
    return out


def name16(M, d_in, d_out, r):
    return f"XAB_H_M{M}_{d_in}x{r}x{r}x{d_out}"


def main():
    fp16 = sys.argv[1] == "--fp16"
    if fp16:
        deeploy = load_summary(sys.argv[2])
        out_csv = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(HERE), "data", "memory_compare_fp16.csv")
    elif sys.argv[1] == "--logs":
        deeploy = load_logs(sys.argv[2], sys.argv[3])
        out_csv = sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(HERE), "data", "memory_compare.csv")
    else:
        deeploy = load_summary(sys.argv[1])
        out_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "data", "memory_compare.csv")

    rows = []
    elem = 2 if fp16 else 4
    for M, d_in, d_out, r in ALL:
        model = name16(M, d_in, d_out, r) if fp16 else name(M, d_in, d_out, r)
        (akb, ap), (bkb, bp), (gkb, gp), ap32, bp32 = harp_memory(M, d_in, d_out, r)
        # whole LoRA branch tensors, as Deeploy has to hold them in L2: x, base, out, W_down, W_up, lora_down
        tensors = elem * (M * d_in + 2 * M * d_out + d_in * r + r * d_out + M * r)
        row = {
            "model": model, "family": family((M, d_in, d_out)), "shape_label": SHAPES[(M, d_in, d_out)],
            "M": M, "d_in": d_in, "d_out": d_out, "rank": r,
            "harp_A_kb_fp16": round(akb, 1), "harp_B_kb_fp16": round(bkb, 1), "harp_merge_kb_fp16": round(gkb, 1),
            "harp_peak_layer_kb_fp16": round(max(akb, bkb, gkb), 1),
            "harp_peak_layer_kb_fp32": round(2 * max(akb, bkb, gkb), 1),
            "harp_pieces_A": ap, "harp_pieces_B": bp, "harp_pieces_merge": gp,
            "harp_pieces_A_fp32": ap32, "harp_pieces_B_fp32": bp32,
            ("tensors_kb_fp16" if fp16 else "tensors_kb_fp32"): round(tensors / 1024, 1),
        }
        d = deeploy.get(model)
        if d:
            mem, tiles = d
            row.update({
                "deeploy_L1_bytes": mem.get("L1", (None,))[0],
                "deeploy_L2_bytes": mem.get("L2", (None,))[0],
                "deeploy_L3_bytes": mem.get("L3", (None,))[0],
                "deeploy_tiles_A": tiles.get("A"),
                "deeploy_tiles_B_merge": tiles.get("B"),
            })
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    have = [r for r in rows if r.get("deeploy_L1_bytes") is not None]
    print(f"wrote {out_csv}: {len(rows)} points, {len(have)} with Deeploy memory data")
    print(f"{'model':28s} {'HARP A/B/merge KB(fp16)':>24s} {'pieces A/B/m':>12s} {'tensors KB':>13s} "
          f"{'Deeploy L1 B':>12s} {'L2 B':>10s} {'tiles A/B':>9s} {'HARP A@fp32':>11s}")
    for r in have:
        print(f"{r['model'][7:]:28s} {r['harp_A_kb_fp16']:7.1f}/{r['harp_B_kb_fp16']:6.1f}/{r['harp_merge_kb_fp16']:6.1f}"
              f"  {r['harp_pieces_A']:4d}/{r['harp_pieces_B']}/{r['harp_pieces_merge']}"
              f"  {r.get('tensors_kb_fp32', r.get('tensors_kb_fp16')):12.1f} {r['deeploy_L1_bytes']:12,d} {r['deeploy_L2_bytes']:10,d}"
              f"  {r.get('deeploy_tiles_A')}/{r.get('deeploy_tiles_B_merge')}   {r['harp_pieces_A_fp32']}")


if __name__ == "__main__":
    main()
