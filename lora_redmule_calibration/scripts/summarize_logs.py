"""Summarize the archived Deeploy logs (data/logs/deeploy_logs.tar.gz) into one CSV, one row per run.

Columns: milestone, run (L2/L3, profiled or not), model, status, runtime (cycles, the overall Runtime line),
and, for profiled runs, the per-layer cycle counts from --profileMicrobenchmark.

Only runtimes from runs WITHOUT profiling are reliable totals: --profileMicrobenchmark resets the counter the
overall Runtime reads. On RedMulE the per-layer counters also miss RedMulE's own compute (core 0 waits on the
accelerator without counting cycles), so per-layer numbers on RedMulE show core-side setup only.

Usage: python summarize_logs.py <extracted log dir> <out.csv>
"""
import csv
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse(path):
    text = ANSI.sub("", open(path, errors="replace").read())
    m = re.search(r"^Runtime: (\d+) cycles", text, re.M)
    runtime = int(m.group(1)) if m else None
    e = re.search(r"Errors: (\d+) out of (\d+)", text)
    if e:
        status = "pass" if e.group(1) == "0" else f"wrong ({e.group(1)}/{e.group(2)})"
    elif "TIMED OUT" in text:
        status = "timeout"
    elif runtime is None and "POST_BUILD" in text:
        status = "sim_incomplete"  # built, but the simulation never reported (time limit or stopped by hand)
    else:
        status = "failed"
    steps, name = [], None
    for line in text.splitlines():
        s = re.match(r"=== Performance Statistics: (\S+) ===", line)
        if s:
            name = s.group(1)
        c = re.match(r"Cycles:\s+(\d+)", line)
        if c and name:
            steps.append(f"{name}={c.group(1)}")
            name = None
    return runtime, status, ";".join(steps)


def main():
    root, out = sys.argv[1:3]
    rows = []
    for dirpath, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            if not f.endswith(".log"):
                continue
            rel = os.path.relpath(dirpath, root).split(os.sep)
            milestone, run = rel[0], "/".join(rel[1:]) or "-"
            profiled = "prof" in run.replace("noprof", "") or milestone.endswith("_profiled")
            runtime, status, steps = parse(os.path.join(dirpath, f))
            rows.append({
                "milestone": milestone,
                "run": run,
                "model": f[:-4],
                "profiled": int(profiled),
                "status": status,
                "runtime_cycles": runtime,
                "runtime_reliable": int(not profiled and runtime is not None),
                "per_layer_cycles": steps,
            })
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} runs")


if __name__ == "__main__":
    main()
