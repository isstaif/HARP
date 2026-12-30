#!/usr/bin/env bash
# Create the Deeploy container used for the RedMulE measurements and check out TrainDeeploy in it, in the state
# the measurements were taken with. Run on the host, before build_gvsoc_redmule.sh and the setup scripts.
#
#   bash deeploy/create_container.sh          create container $CONTAINER and install TrainDeeploy
#   bash deeploy/create_container.sh check    only print the state of an existing container
#
# Settings: CONTAINER (deeploy_main), IMAGE (the digest used here), MOUNT (host folder mounted at /app/Deeploy;
# empty for none; the scripts copy files with docker cp and don't need it).
set -euo pipefail

CONTAINER=${CONTAINER:-deeploy_main}
IMAGE=${IMAGE:-ghcr.io/pulp-platform/deeploy@sha256:ae244974ada24932c14e99f73f30d5d6714a70905c799fab396ba84cc6100f4d}
MOUNT=${MOUNT-}
TRAINDEEPLOY_URL=https://github.com/runwangdl/TrainDeeploy
TRAINDEEPLOY_COMMIT=6711cc41e176d09f6dd3c052f0673e2dbcdf2ec9    # origin/feat/redmule when measured
TRAINLIB_COMMIT=6f0831ae6e15535c2b850d9252bbc6e2d342b79d        # pulp-trainlib as checked out when measured
ROOT=/app/DeeployGit/TrainDeeploy

check() {
    sudo docker exec "$CONTAINER" bash -lc "
        cd $ROOT &&
        echo \"TrainDeeploy: \$(git rev-parse HEAD) (expected $TRAINDEEPLOY_COMMIT)\" &&
        echo \"pulp-trainlib: \$(git -C TargetLibraries/PULPOpen/third_party/pulp-trainlib rev-parse HEAD) (expected $TRAINLIB_COMMIT)\" &&
        echo \"Deeploy package: \$(python -c 'import Deeploy, os; print(os.path.dirname(Deeploy.__file__))') (expected $ROOT/Deeploy)\" &&
        /app/install/llvm/bin/clang --version | head -1 &&
        echo \"gvsoc (stock, no RedMulE): \$(ls -d /app/install/gvsoc 2>/dev/null || echo missing)\" &&
        echo \"gvsoc_redmule: \$(ls -d /app/install/gvsoc_redmule 2>/dev/null || echo 'not built yet: run build_gvsoc_redmule.sh')\""
}

if [ "${1:-}" = check ]; then
    check
    exit
fi

if sudo docker container inspect "$CONTAINER" >/dev/null 2>&1; then
    echo "container $CONTAINER already exists; remove it or set CONTAINER=<name>" >&2
    exit 1
fi

sudo docker pull "$IMAGE"
sudo docker run -dit --name "$CONTAINER" ${MOUNT:+-v "$MOUNT:/app/Deeploy"} "$IMAGE" /bin/bash

sudo docker exec "$CONTAINER" bash -lc "
    set -e
    mkdir -p /app/DeeployGit && cd /app/DeeployGit
    git clone $TRAINDEEPLOY_URL TrainDeeploy && cd TrainDeeploy
    git checkout --detach $TRAINDEEPLOY_COMMIT
    git submodule update --init --recursive
    git -C TargetLibraries/PULPOpen/third_party/pulp-trainlib checkout --detach $TRAINLIB_COMMIT
    pip install -e .
"
check
echo "next: bash deeploy/build_gvsoc_redmule.sh && bash deeploy/setup_redmule_container.sh"
