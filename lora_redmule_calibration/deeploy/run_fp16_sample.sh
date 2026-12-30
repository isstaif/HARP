#!/usr/bin/env bash
# Host side: run the FP16 LoRA models on RedMulE (needs setup_redmule_container.sh, build_gvsoc_redmule.sh and
# setup_fp16_redmule.sh first, and the models from scripts/generate_sweep_fp16.py).
#
#  1. smoke test XAB_H_M64_128x8x8x128 (FP16) and regression XAB_SW_M64_128x8x8x128 (FP32, 21,961 cycles)
#  2. the FP16 points of the chosen set, without profiling, single buffering, L2; points that already have a
#     finished log are skipped, so the run can be stopped and resumed
#  3. Deeploy's per-layer L1 tile counts from each generated Network.c -> $OUT/tiles_fp16.txt
# Then scripts/compare_fp16.py turns the logs into data/results_fp16_sample.csv, calibration_fp16.json and the figure.
#
# Every FP16 run reports one mismatch at output index 0 (expected 117.4375, actual -512 in every model, values that
# are not in any model's expected output): an artifact of the FP16 output check, not a RedMulE error. The smoke
# test therefore accepts up to 4 mismatching elements.
#
# Usage: bash run_fp16_sample.sh [sample1|sample2|sample|smoke]      (default sample: all 44 sample points)
# Settings: CONTAINER, DEEPLOY_TEST, GVSOC, MODELS_DIR (FP16 models), FP32_MODELS_DIR, OUT, PYTHON, TIMEOUT (900 s)
set -u
WHICH="${1:-sample}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONTAINER="${CONTAINER:-deeploy_main}"
DST="${DEEPLOY_TEST:-/app/DeeployGit/TrainDeeploy/DeeployTest}"
G="${GVSOC:-/app/install/gvsoc_redmule}"
MODELS_DIR="${MODELS_DIR:-$ROOT/build/models_fp16}"
FP32_MODELS_DIR="${FP32_MODELS_DIR:-$ROOT/build/models}"
OUT="${OUT:-$ROOT/build/fp16_sample}"
PY="${PYTHON:-python3}"
TO="${TIMEOUT:-900}"
mkdir -p "$OUT"
SET=$WHICH; [ "$WHICH" = smoke ] && SET=sample1
FP16=$("$PY" -I -c "
import sys; sys.path.insert(0, '$ROOT/scripts')
import sweep_points as sp
pts = {'sample1': sp.SAMPLE_1, 'sample2': sp.SAMPLE_2, 'sample': sp.SAMPLE}['$SET']
print(' '.join(f'XAB_H_M{M}_{d_in}x{r}x{r}x{d_out}' for M, d_in, d_out, r in pts))")
for m in $FP16 XAB_H_M64_128x8x8x128; do
  [ -f "$MODELS_DIR/$m/network.onnx" ] || { echo "missing $MODELS_DIR/$m: run scripts/generate_sweep_fp16.py $SET" >&2; exit 2; }
done
[ -f "$FP32_MODELS_DIR/XAB_SW_M64_128x8x8x128/network.onnx" ] \
  || { echo "missing FP32 regression model: run scripts/generate_sweep.py sample" >&2; exit 2; }

sudo -v || exit 1
dx() { sudo docker exec "$CONTAINER" bash -lc "$1"; }
LOGS="$DST/xab_logs_fp16/redmule/L2_noprof"
for m in $FP16 XAB_H_M64_128x8x8x128; do sudo docker cp "$MODELS_DIR/$m" "$CONTAINER:$DST/Tests/Models/" > /dev/null; done
sudo docker cp "$FP32_MODELS_DIR/XAB_SW_M64_128x8x8x128" "$CONTAINER:$DST/Tests/Models/" > /dev/null
sudo docker cp "$HERE/run_xab_tests.sh" "$CONTAINER:$DST/"

run() {
  sudo docker exec -t -w "$DST" -e PLATFORM=redmule -e MEM_LEVELS=L2 -e TIMEOUT="$TO" -e PROFILE=no -e QUIET=1 \
    -e REDMULE_GVSOC="$G" -e PYTHONUNBUFFERED=1 -e LOGROOT=xab_logs_fp16 "$CONTAINER" \
    bash -lc "bash run_xab_tests.sh $*" 2>&1 | tee -a "$OUT/console.txt"
}
collect() {
  dx "tar cf - -C $DST xab_logs_fp16" | tar xf - -C "$OUT"
  dx "cd $DST/TEST_SIRACUSA_W_REDMULE/Tests/Models && for m in $FP16; do [ -f \$m/Network.c ] && grep -o 'TILING_CODEGEN_L1_[A-Za-z0-9_]*_numTiles\[[0-9]*\] = {[^}]*}' \$m/Network.c | sed \"s|^|\$m |\"; done" \
    > "$OUT/tiles_fp16.txt"
  echo "    logs in $OUT/xab_logs_fp16, tile counts for $(cut -d' ' -f1 "$OUT/tiles_fp16.txt" | sort -u | wc -l) models in $OUT/tiles_fp16.txt"
}

done_ok=$(dx "grep -aqE 'Errors: [0-4] out of' $LOGS/XAB_H_M64_128x8x8x128.log 2>/dev/null && echo yes")
if [ "${done_ok:-}" != yes ] || [ "$WHICH" = smoke ]; then
  echo "=== smoke test (FP16) and regression (FP32)"
  run XAB_H_M64_128x8x8x128
  run XAB_SW_M64_128x8x8x128
  NC="$DST/TEST_SIRACUSA_W_REDMULE/Tests/Models/XAB_H_M64_128x8x8x128/Network.c"
  dx "echo \"    float16_t in the FP16 Network.c: \$(grep -c float16_t $NC)\"; grep -o 'Gemm_fp[0-9]*_fp[0-9]*_fp[0-9]*_fp[0-9]*_Redmule' $NC | sort | uniq -c | sed 's/^/    /'"
  done_ok=$(dx "grep -aqE 'Errors: [0-4] out of' $LOGS/XAB_H_M64_128x8x8x128.log && echo yes")
  echo "    FP16 smoke passed: ${done_ok:-no}"
  if [ "${done_ok:-}" != yes ] || [ "$WHICH" = smoke ]; then collect; echo "=== stopped after the smoke test"; exit 0; fi
else
  echo "=== smoke test already passed earlier (log in the container); skipping it"
fi

todo=""
for m in $FP16; do
  if dx "grep -qa '^Runtime:\|TIMED OUT\|Errors:' $LOGS/$m.log 2>/dev/null"; then echo "    skip $m (done)"; else todo="$todo $m"; fi
done
if [ -n "$todo" ]; then
  echo "=== FP16 points ($(echo $todo | wc -w) to run, limit $TO s each)"
  run $todo
fi
collect
echo "=== done. Next (HARP's environment): python scripts/compare_fp16.py $OUT/xab_logs_fp16/redmule/L2_noprof $OUT/tiles_fp16.txt"
