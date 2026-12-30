#!/usr/bin/env bash
# Host side: Deeploy code generation only (no build, no simulation) on Siracusa_w_redmule, collecting Deeploy's
# memory report (L1/L2/L3 bytes) and per-layer L1 tile counts.
#   PRECISION=fp32 (default): all 84 FP32 sweep models (scripts/generate_sweep.py all; setup_redmule_container.sh)
#   PRECISION=fp16:           all 84 FP16 models (scripts/generate_sweep_fp16.py all; setup_fp16_redmule.sh)
# Output: $OUT/summary.txt, then: python scripts/mem_compare.py $OUT/summary.txt   (fp16: --fp16 $OUT/summary.txt)
# Settings: CONTAINER, DEEPLOY_TEST, MODELS_DIR, OUT, PRECISION, PYTHON
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONTAINER="${CONTAINER:-deeploy_main}"
DST="${DEEPLOY_TEST:-/app/DeeployGit/TrainDeeploy/DeeployTest}"
PRECISION="${PRECISION:-fp32}"
PY="${PYTHON:-python3}"
if [ "$PRECISION" = fp16 ]; then
  MODELS_DIR="${MODELS_DIR:-$ROOT/build/models_fp16}"
  OUT="${OUT:-$ROOT/build/memory_fp16}"
  MODELS=$("$PY" -I -c "
import sys; sys.path.insert(0, '$ROOT/scripts')
import sweep_points as sp
print(' '.join(f'XAB_H_M{M}_{d_in}x{r}x{r}x{d_out}' for M, d_in, d_out, r in sp.ALL))")
else
  MODELS_DIR="${MODELS_DIR:-$ROOT/build/models}"
  OUT="${OUT:-$ROOT/build/memory}"
  MODELS=$("$PY" -I "$ROOT/scripts/sweep_points.py" all)
fi
mkdir -p "$OUT"
for m in $MODELS; do [ -f "$MODELS_DIR/$m/network.onnx" ] || { echo "missing $MODELS_DIR/$m" >&2; exit 2; }; done
sudo -v || exit 1
for m in $MODELS; do sudo docker cp "$MODELS_DIR/$m" "$CONTAINER:$DST/Tests/Models/" > /dev/null; done
sudo docker exec "$CONTAINER" mkdir -p "$DST/xab_sweep"
sudo docker cp "$HERE/deeploy_memory.sh" "$CONTAINER:$DST/xab_sweep/"
sudo docker exec -t -w "$DST" "$CONTAINER" bash -lc "bash xab_sweep/deeploy_memory.sh $MODELS" 2>&1 | tee "$OUT/console.txt"
sudo docker exec -w "$DST" "$CONTAINER" cat xab_mem/summary.txt > "$OUT/summary.txt"
echo "=== done: $OUT/summary.txt"
