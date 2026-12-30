#!/usr/bin/env bash
# Host side: build the RedMulE-enabled gvsoc inside the Deeploy container (see build_gvsoc_redmule_inner.sh).
# The image's own gvsoc (ghcr.io/pulp-platform/deeploy:main) has no RedMulE model: RedMulE kernels hang on it.
# Usage: bash build_gvsoc_redmule.sh          (CONTAINER=deeploy_main by default)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CONTAINER="${CONTAINER:-deeploy_main}"
LOG="${LOG:-$(dirname "$HERE")/build/gvsoc_redmule_build.log}"
mkdir -p "$(dirname "$LOG")"
sudo -v || exit 1
sudo docker cp "$HERE/build_gvsoc_redmule_inner.sh" "$CONTAINER:/app/build_gvsoc_redmule.sh"
sudo docker exec -t "$CONTAINER" bash -lc "bash /app/build_gvsoc_redmule.sh" 2>&1 | tee "$LOG"
echo "=== exit code: ${PIPESTATUS[0]}  (log: $LOG)"
