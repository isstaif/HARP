#!/usr/bin/env bash
# Host side: Deeploy code generation only (no build, no simulation) for all 84 FP32 sweep models on
# Siracusa_w_redmule, collecting Deeploy's memory report (L1/L2/L3 bytes) and per-layer L1 tile counts.
# Needs the container patched with setup_redmule_container.sh and the models from scripts/generate_sweep.py all.
# Output: $OUT/summary.txt, then: python scripts/mem_compare.py $OUT/summary.txt
# Settings: CONTAINER, DEEPLOY_TEST, MODELS_DIR, OUT, PYTHON
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONTAINER="${CONTAINER:-deeploy_main}"
DST="${DEEPLOY_TEST:-/app/DeeployGit/TrainDeeploy/DeeployTest}"
MODELS_DIR="${MODELS_DIR:-$ROOT/build/models}"
OUT="${OUT:-$ROOT/build/memory}"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"
MODELS=$("$PY" -I "$ROOT/scripts/sweep_points.py" all)
sudo -v || exit 1
for m in $MODELS; do sudo docker cp "$MODELS_DIR/$m" "$CONTAINER:$DST/Tests/Models/" > /dev/null; done
sudo docker exec "$CONTAINER" mkdir -p "$DST/xab_sweep"
sudo docker cp "$HERE/deeploy_memory.sh" "$CONTAINER:$DST/xab_sweep/"
sudo docker exec -t -w "$DST" "$CONTAINER" bash -lc "bash xab_sweep/deeploy_memory.sh $MODELS" 2>&1 | tee "$OUT/console.txt"
sudo docker exec -w "$DST" "$CONTAINER" cat xab_mem/summary.txt > "$OUT/summary.txt"
echo "=== done: $OUT/summary.txt"
