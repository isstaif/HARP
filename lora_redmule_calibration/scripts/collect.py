"""Collect sweep results from run_xab_tests.sh logs and join them with HARP's predictions.

Usage: python collect.py <logroot>/redmule harp_predictions.csv results.csv
For each model: total runtime from the run without profiling (the reliable one), pass/fail, and the
per-step cycles from the profiled run (A = lora_down, B+merge = lora_up_merge on the fused models).
"""
import csv
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def read(path):
    if not os.path.isfile(path):
        return None
    with open(path, errors="replace") as f:
        return ANSI.sub("", f.read())


def total(log):
    m = re.search(r"^Runtime: (\d+) cycles", log or "", re.M)
    return int(m.group(1)) if m else None


def status(log):
    if log is None:
        return "not run"
    if re.search(r"Errors: 0 out of", log):
        return "pass"
    if "TIMED OUT" in log:
        return "timeout"
    if total(log) is None and "POST_BUILD" in log and "Errors:" not in log:
        # built, but the simulation never reported: stopped by the run's time limit or by hand
        return "sim_incomplete"
    m = re.search(r"Errors: (\d+) out of", log)
    if m:
        return f"wrong ({m.group(1)} errors)"
    return "failed"


def steps(log):
    out, name = {}, None
    for line in (log or "").splitlines():
        m = re.match(r"=== Performance Statistics: (\S+) ===", line)
        if m:
            name = m.group(1)
        m = re.match(r"Cycles:\s+(\d+)", line)
        if m and name:
            out[name] = int(m.group(1))
            name = None
    return out


def tiles(path):
    """{model: {"A": tiles, "B": tiles}} from run_xab_sweep.sh's tiles.txt ("<model> ..._<layer>_numTiles[n] = {0, ..., N}")."""
    out = {}
    if not path or not os.path.isfile(path):
        return out
    for line in open(path):
        m = re.match(r"(\S+) TILING_CODEGEN_L1_(\S+)_numTiles\[\d+\] = \{([^}]*)\}", line.strip())
        if not m:
            continue
        model, layer, vals = m.groups()
        n = int(vals.split(",")[-1])
        key = "A" if layer.endswith("lora_down") else "B" if layer.endswith("lora_up_merge") else layer
        out.setdefault(model, {})[key] = n
    return out


def main():
    root, harp_csv, out_csv = sys.argv[1:4]
    tile_counts = tiles(sys.argv[4] if len(sys.argv) > 4 else None)
    harp = list(csv.DictReader(open(harp_csv)))
    # Calibrated HARP model (calibrate.py), if it has been applied
    cal_csv = os.path.join(os.path.dirname(os.path.abspath(harp_csv)), "harp_calibrated.csv")
    cal = {c["model"]: c for c in csv.DictReader(open(cal_csv))} if os.path.isfile(cal_csv) else {}
    rows = []
    for h in harp:
        model = h["model"]
        mem = "L3" if h["M"] == "1024" else "L2"
        np_log = read(os.path.join(root, f"{mem}_noprof", f"{model}.log"))
        p_log = read(os.path.join(root, f"{mem}_prof", f"{model}.log"))
        if np_log is None and p_log is None:
            continue
        st = steps(p_log)
        a = next((v for k, v in st.items() if k.endswith("lora_down")), None)
        bm = next((v for k, v in st.items() if k.endswith("lora_up_merge")), None)
        t = total(np_log)
        row = dict(h)
        row.update({
            "mem": mem,
            "status": status(np_log),
            "deeploy_total": t,
            "deeploy_A": a,
            "deeploy_B_merge": bm,
            "deeploy_kernels": (a + bm) if a is not None and bm is not None else None,
            "ratio_total": round(t / int(h["harp_total"]), 3) if t else None,
            "ratio_kernels": round((a + bm) / int(h["harp_total"]), 3) if a is not None and bm is not None else None,
        })
        tc = tile_counts.get(model, {})
        row["tiles_A"] = tc.get("A")
        row["tiles_B"] = tc.get("B")
        c = cal.get(model)
        if c:
            row["harp_cal_total"] = int(c["harp_cal_total"])
            row["harp_cal_tiling"] = int(c["harp_cal_tiling"])
            row["tiles_A_est"] = int(c["tiles_A_est"])
            row["ratio_cal"] = round(t / int(c["harp_cal_total"]), 3) if t else None
        rows.append(row)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["model"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}: {len(rows)} points, "
          f"{sum(r['status'] == 'pass' for r in rows)} passed")
    for r in rows:
        print(f"  {r['model']:30s} {r['status']:8s} total={r['deeploy_total']}  kernels={r['deeploy_kernels']}  "
              f"harp={r['harp_total']}  total/harp={r['ratio_total']}  total/harp_cal={r.get('ratio_cal')}")


if __name__ == "__main__":
    main()
