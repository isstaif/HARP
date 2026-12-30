#!/usr/bin/env bash
# Host side: add an FP16 path for RedMulE to the container's TrainDeeploy (on top of setup_redmule_container.sh).
#
# TrainDeeploy's RedMulE bindings and kernels are FP32 only, and its C code does not define float16_t. The gvsoc
# light_redmule model supports FP16 (compute mode 3, 2-byte elements). The patch in patches/fp16/ adds:
#   TargetLibraries/PULPOpen/inc/types.h          typedef __fp16 float16_t (storage type; RedMulE computes on it)
#   TargetLibraries/PULPOpen/src/Matmul_fp16_Redmule.c (new) + inc/kernel/Matmul.h
#                                                 FP16 RedMulE kernels: same registers, compute mode 3
#   Deeploy/Targets/Redmule/Bindings.py           FP16 MatMul and Gemm bindings, before the FP32 ones
#   Deeploy/Targets/Redmule/Templates/MatmulTemplate.py   parallel zeroing, generic in the element type
#   Deeploy/Targets/Redmule/Templates/GEMMTemplate.py     pointer casts follow the element width
#   DeeployTest/testUtils/codeGenerate.py         FP16 outputs are compared as floats
#   DeeployTest/Platforms/Siracusa/src/deeploytest.c       compare in the output type; FP16 tolerance 1e-3
#                                                 (absolute or relative); FP32 keeps its 1e-4 check
#
# Preflight: the container's clang must accept __fp16 for rv32imf_xpulpv2, and every file must match the version
# the patch was written for (MatmulTemplate.py = the parallel-zeroing template from setup_redmule_container.sh).
# Otherwise nothing is changed. Changed files are backed up once as <file>.orig_fp16.
#
# Usage: bash setup_fp16_redmule.sh        (CONTAINER, DEEPLOY_ROOT may be overridden)
#        bash setup_fp16_redmule.sh undo   (restore the backups, remove the new kernel file)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PATCH="$HERE/patches/fp16"
CONTAINER="${CONTAINER:-deeploy_main}"
TD="${DEEPLOY_ROOT:-/app/DeeployGit/TrainDeeploy}"
NEWFILE=TargetLibraries/PULPOpen/src/Matmul_fp16_Redmule.c
declare -A MD5=(
  [TargetLibraries/PULPOpen/inc/types.h]=e8f585b6376f1e3c444982a826fa9d2d
  [TargetLibraries/PULPOpen/inc/kernel/Matmul.h]=d187cfffc15317d9917bde957d8aa1cf
  [Deeploy/Targets/Redmule/Bindings.py]=fcc9161f416788e4b740813aa435ae4d
  [Deeploy/Targets/Redmule/Templates/GEMMTemplate.py]=cdcc4d6516a6782b4aaf1adf46b5a053
  [Deeploy/Targets/Redmule/Templates/MatmulTemplate.py]=912b6e9ca806c8d582bb93f7db868f95
  [DeeployTest/testUtils/codeGenerate.py]=392c4eb6f6e8eaf20057690ddc13645d
  [DeeployTest/Platforms/Siracusa/src/deeploytest.c]=a44cb3e2aa1b1d7f11e427a46cb2ba69
)
sudo -v || exit 1
dx() { sudo docker exec "$CONTAINER" bash -lc "$1"; }

if [ "${1:-}" = undo ]; then
  for f in "${!MD5[@]}"; do dx "f=$TD/$f; [ -f \$f.orig_fp16 ] && mv \$f.orig_fp16 \$f && echo restored \$f"; done
  dx "rm -f $TD/$NEWFILE && echo removed $TD/$NEWFILE"
  exit 0
fi

echo "=== preflight"
dx 'cat > /tmp/fp16_check.c <<EOF
typedef __fp16 float16_t;
volatile float16_t a = 1.5f, b[2] = {0.25, -3.0};
float f(void) { float16_t c = 0; return (float)a * (float)b[1] + (float)c; }
EOF
CC=$(ls /app/install/llvm/bin/clang 2>/dev/null || command -v clang)
$CC --target=riscv32-unknown-elf -march=rv32imf_xpulpv2 -c /tmp/fp16_check.c -o /tmp/fp16_check.o && echo "    __fp16 OK with $CC"' \
  || { echo "    the container compiler rejects __fp16 for rv32imf_xpulpv2; nothing changed" >&2; exit 1; }
for f in "${!MD5[@]}"; do
  cur=$(dx "f=$TD/$f; [ -f \$f.orig_fp16 ] && md5sum < \$f.orig_fp16 || md5sum < \$f" | cut -d' ' -f1)
  if [ "$cur" != "${MD5[$f]}" ]; then
    echo "    $f differs from the version this patch was written for ($cur); nothing changed" >&2
    [ "$f" = Deeploy/Targets/Redmule/Templates/MatmulTemplate.py ] && echo "    (run setup_redmule_container.sh first)" >&2
    exit 1
  fi
done
echo "    all 7 files match"

echo "=== installing"
for f in "${!MD5[@]}"; do
  dx "f=$TD/$f; [ -f \$f.orig_fp16 ] || cp \$f \$f.orig_fp16"
  sudo docker cp "$PATCH/$f" "$CONTAINER:$TD/$f"
done
sudo docker cp "$PATCH/$NEWFILE" "$CONTAINER:$TD/$NEWFILE"
echo "    done (backups *.orig_fp16; undo: bash $0 undo)"
