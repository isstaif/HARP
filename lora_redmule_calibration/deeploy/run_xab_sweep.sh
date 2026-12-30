#!/usr/bin/env bash
# Host side: run the LoRA design-space sweep (fused FP32 LoRA projections) on RedMulE in a Deeploy container.
#
# Usage:  bash run_xab_sweep.sh sample|all          (PROFILE=both|no|only, default both)
#
# Needs: the container set up with setup_redmule_container.sh (RedMulE gvsoc + Deeploy patches), and the
# sweep models generated with scripts/generate_sweep.py into $MODELS_DIR.
# Points that already have a finished log are skipped, so the sweep can be stopped and resumed.
#
# Settings (environment variables):
#   CONTAINER    Deeploy container name                       (default deeploy_main)
#   DEEPLOY_TEST DeeployTest folder inside the container      (default /app/DeeployGit/TrainDeeploy/DeeployTest)
#   GVSOC        RedMulE-enabled gvsoc inside the container   (default /app/install/gvsoc_redmule)
#   MODELS_DIR   host folder with the generated XAB_SW_* models (default <this folder>/../build/models)
#   OUT          host folder for logs and results             (default <this folder>/../build/sweep_<which>)
#   PYTHON       host python (stdlib only is needed here)     (default python3)
set -u
WHICH="${1:-sample}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONTAINER="${CONTAINER:-deeploy_main}"
DST="${DEEPLOY_TEST:-/app/DeeployGit/TrainDeeploy/DeeployTest}"
G="${GVSOC:-/app/install/gvsoc_redmule}"
MODELS_DIR="${MODELS_DIR:-$ROOT/build/models}"
OUT="${OUT:-$ROOT/build/sweep_$WHICH}"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"
MODELS=$("$PY" -I "$ROOT/scripts/sweep_points.py" "$WHICH")
for m in $MODELS; do
  [ -f "$MODELS_DIR/$m/network.onnx" ] || { echo "missing model $MODELS_DIR/$m: run scripts/generate_sweep.py $WHICH $MODELS_DIR" >&2; exit 2; }
done
L3=$(for m in $MODELS; do case $m in XAB_SW_M1024_576x*) echo -n "$m ";; esac; done)
L2=$(for m in $MODELS; do case $m in XAB_SW_M1024_576x*) ;; *) echo -n "$m ";; esac; done)
echo "=== $WHICH: $(echo $L2 | wc -w) points at L2, $(echo $L3 | wc -w) at L3"

sudo -v || exit 1
echo "=== copying models"
for m in $MODELS; do sudo docker cp "$MODELS_DIR/$m" "$CONTAINER:$DST/Tests/Models/" >/dev/null; done
sudo docker cp "$HERE/run_xab_tests.sh" "$CONTAINER:$DST/"

run() {   # $1 = mem level, rest = models; skip models whose log already has a result
  local mem=$1; shift
  local todo=""
  for m in "$@"; do
    if sudo docker exec -w "$DST" "$CONTAINER" bash -c \
        "grep -qa '^Runtime:\|FAILED\|TIMED OUT' xab_logs_sweep/redmule/${mem}_noprof/$m.log 2>/dev/null && \
         { [ '${PROFILE:-both}' = no ] || grep -qa 'Errors:\|FAILED' xab_logs_sweep/redmule/${mem}_prof/$m.log 2>/dev/null; }"; then
      echo "    skip $m (done)"
    else todo="$todo $m"; fi
  done
  [ -z "$todo" ] && return
  sudo docker exec -t -w "$DST" -e PLATFORM=redmule -e MEM_LEVELS=$mem -e TIMEOUT=900 -e QUIET=1 \
    -e PROFILE="${PROFILE:-both}" -e REDMULE_GVSOC=$G -e PYTHONUNBUFFERED=1 -e LOGROOT=xab_logs_sweep "$CONTAINER" \
    bash -lc "bash run_xab_tests.sh $todo" 2>&1 | tee -a "$OUT/console.txt"
}
[ -n "$L2" ] && run L2 $L2
[ -n "$L3" ] && run L3 $L3

sudo docker exec -w "$DST" "$CONTAINER" bash -lc "tar cf - xab_logs_sweep/redmule" | tar xf - -C "$OUT"
# Deeploy's L1 tile count per layer, from the generated code: lines "<model> <layer>_numTiles[n] = {0, ..., N}"
sudo docker exec -w "$DST/TEST_SIRACUSA_W_REDMULE/Tests/Models" "$CONTAINER" bash -c \
  "for m in $MODELS; do [ -f \$m/Network.c ] && grep -o 'TILING_CODEGEN_L1_[A-Za-z0-9_]*_numTiles\[[0-9]*\] = {[^}]*}' \$m/Network.c | sed \"s|^|\$m |\"; done" \
  > "$OUT/tiles.txt"
echo "    tile counts for $(cut -d' ' -f1 "$OUT/tiles.txt" | sort -u | wc -l) models -> $OUT/tiles.txt"
"$PY" -I "$ROOT/scripts/collect.py" "$OUT/xab_logs_sweep/redmule" "$ROOT/data/harp_predictions.csv" "$OUT/results.csv" "$OUT/tiles.txt"
echo "=== ALL DONE (results: $OUT/results.csv)"
