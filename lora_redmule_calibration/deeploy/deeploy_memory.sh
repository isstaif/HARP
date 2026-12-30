#!/usr/bin/env bash
# Run INSIDE the container, from DeeployTest: Deeploy code generation only (no build, no simulation) for the
# given models on Siracusa_w_redmule, printing Deeploy's memory report and per-layer L1 tile counts.
# Uses the same generator command and memory settings as testRunner_tiled_siracusa_w_redmule.py.
#
# Usage: bash xab_sweep/deeploy_memory.sh MODEL...      (output: xab_mem/<model>.log, xab_mem/summary.txt)
set -u
cd "$(dirname "$0")/.."
OUT=xab_mem
GEN=TEST_XAB_MEM
mkdir -p "$OUT"
: > "$OUT/summary.txt"
for m in "$@"; do
  mem=L2; case $m in XAB_SW_M1024_576x*) mem=L3;; esac
  log="$OUT/$m.log"
  echo ">>> $m ($mem)"
  timeout 300 python testMVP.py -d "$GEN/Tests/Models/$m" -t "Tests/Models/$m" -p Siracusa_w_redmule -v \
    --defaultMemLevel=$mem --l1=128000 --l2=2000000 --memAllocStrategy=MiniMalloc --searchStrategy=random-max \
    > "$log" 2>&1
  rc=$?
  report=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -a -E '^\[Deeploy\]   L[123] ' | tr -s ' ')
  tiles=$(grep -o 'TILING_CODEGEN_L1_[A-Za-z0-9_]*_numTiles\[[0-9]*\] = {[^}]*}' "$GEN/Tests/Models/$m/Network.c" 2>/dev/null)
  {
    echo "MODEL $m rc=$rc"
    echo "$report"
    echo "$tiles"
  } >> "$OUT/summary.txt"
  echo "    rc=$rc $(echo "$report" | grep -a ' L1 ' | cut -c1-80)"
done
echo "=== done: $OUT/summary.txt"
