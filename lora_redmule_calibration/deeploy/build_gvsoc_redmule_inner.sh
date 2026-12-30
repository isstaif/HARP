#!/usr/bin/env bash
# Runs INSIDE deeploy_main. Builds the RedMulE-enabled gvsoc (runwangdl/gvsoc @ 35d00d1, whose
# Siracusa target includes light_redmule) into /app/install/gvsoc_redmule.
# The existing /app/install/gvsoc is not touched.
set -euo pipefail

GVSOC_REPO=https://github.com/runwangdl/gvsoc.git
GVSOC_COMMIT=35d00d15d7249daaac0de61bd8485fba128e5959   # TrainDeeploy Makefile's GVSOC_COMMIT_HASH
SRC=/app/toolchain_redmule
INSTALL=/app/install/gvsoc_redmule
TRAIN=/app/DeeployGit/TrainDeeploy
mkdir -p "$SRC"

echo "=== [0/4] build packages (the runtime image has gcc and make, but no g++)"
if command -v g++ >/dev/null && command -v ninja >/dev/null && command -v pkg-config >/dev/null; then
  echo "    already installed: $(g++ --version | head -1)"
else
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q g++ build-essential pkg-config python3-dev ninja-build
  echo "    installed: $(g++ --version | head -1)"
fi

echo "=== [1/4] xtensor headers (xtl, xsimd, xtensor)"
# The image built these into /app/install; only build the ones that are missing.
for lib in xtl xsimd xtensor; do
  if [ -d "/app/install/$lib/include" ]; then
    echo "    $lib: found /app/install/$lib"
  else
    echo "    $lib: missing, building"
    make -C "$TRAIN" "/app/install/$lib" TOOLCHAIN_DIR="$SRC" DEEPLOY_INSTALL_DIR=/app/install
  fi
done

echo "=== [2/4] gvsoc source @ ${GVSOC_COMMIT:0:7}"
if [ ! -d "$SRC/gvsoc/.git" ]; then
  git clone "$GVSOC_REPO" "$SRC/gvsoc"
fi
cd "$SRC/gvsoc"
git fetch -q origin "$GVSOC_COMMIT" || true
git checkout -q "$GVSOC_COMMIT"
git submodule update --init --recursive
echo "    gvsoc: $(git log --oneline -1)"
echo "    pulp:  $(git -C pulp log --oneline -1)"
grep -q "LightRedmule" pulp/pulp/chips/siracusa/cluster.py \
  && echo "    RedMulE model present in the Siracusa cluster" \
  || { echo "    ERROR: no RedMulE in pulp/pulp/chips/siracusa/cluster.py"; exit 1; }

echo "=== [3/4] building gvsoc (target siracusa only) into $INSTALL"
echo "    this takes a while; started $(date +%T)"
rm -rf build   # drop a CMake cache left by an earlier failed configure (e.g. without g++)
XTENSOR_INSTALL_DIR=/app/install/xtensor/include \
XTL_INSTALL_DIR=/app/install/xtl/include \
XSIMD_INSTALL_DIR=/app/install/xsimd/include \
  make build TARGETS="siracusa" INSTALLDIR="$INSTALL"
echo "    finished $(date +%T)"

echo "=== [4/4] checking the install"
ls -l "$INSTALL/bin/gvsoc"
grep -rIl "light_redmule" "$INSTALL" 2>/dev/null | head -3 \
  || echo "    (no file named light_redmule found in the install; check the build log)"
echo "=== DONE: RedMulE gvsoc installed at $INSTALL"
