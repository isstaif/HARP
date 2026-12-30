#!/usr/bin/env bash
# Host side: apply the three Deeploy changes the RedMulE LoRA runs depend on, inside the Deeploy container.
# Each changed file is backed up once as <file>.orig. Run build_gvsoc_redmule.sh as well (RedMulE gvsoc).
#
#  1. PULP MatMul tile constraint:    tile sizes int8_t -> uint16_t (437 became -75 and FP32 MatMuls hung)
#  2. RedMulE MatMul tile constraint: the same int8_t -> uint16_t fix
#  3. RedMulE MatMul template:        zero the output on all cores, then start RedMulE (was core 0 alone)
#
# Written against TrainDeeploy (github.com/runwangdl/TrainDeeploy), branch feat/redmule. The template patch
# refuses to apply if the container's original template differs from the one it was written for.
#
# Usage: bash setup_redmule_container.sh        (CONTAINER, DEEPLOY_ROOT may be overridden)
#        bash setup_redmule_container.sh undo   (restore the .orig backups)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CONTAINER="${CONTAINER:-deeploy_main}"
ROOT="${DEEPLOY_ROOT:-/app/DeeployGit/TrainDeeploy}"
PULP_TC="$ROOT/Deeploy/Targets/PULPOpen/TileConstraints/MatMulTileConstraint.py"
RM_TC="$ROOT/Deeploy/Targets/Redmule/TileConstraints/MatmulTileConstraint.py"
RM_TPL="$ROOT/Deeploy/Targets/Redmule/Templates/MatmulTemplate.py"
TPL_ORIG_MD5=3f856146bff8c91b2dbf067d16d7e34a
sudo -v || exit 1
ex() { sudo docker exec "$CONTAINER" bash -c "$1"; }

if [ "${1:-}" = undo ]; then
  for f in "$PULP_TC" "$RM_TC" "$RM_TPL"; do ex "[ -f '$f.orig' ] && mv '$f.orig' '$f' && echo 'restored $f'"; done
  exit 0
fi

for f in "$PULP_TC" "$RM_TC"; do
  echo "=== int8_t -> uint16_t tile sizes: $f"
  ex "set -e; [ -f '$f.orig' ] || cp '$f' '$f.orig'
      sed -i 's/import int8_t\$/import uint16_t/; s/PointerClass(int8_t)/PointerClass(uint16_t)/' '$f'
      grep -n 'PointerClass(uint16_t)' '$f'"
done

echo "=== parallel-zeroing RedMulE MatMul template: $RM_TPL"
cur=$(ex "[ -f '$RM_TPL.orig' ] && md5sum < '$RM_TPL.orig' || md5sum < '$RM_TPL'" | cut -d' ' -f1)
if [ "$cur" != "$TPL_ORIG_MD5" ]; then
  echo "    the container's original template differs from the one this patch was written for ($cur); not patching" >&2
  exit 1
fi
ex "[ -f '$RM_TPL.orig' ] || cp '$RM_TPL' '$RM_TPL.orig'"
sudo docker cp "$HERE/patches/redmule_MatmulTemplate_parallel_zeroing.py" "$CONTAINER:$RM_TPL"
echo "    done (undo: bash $0 undo)"
