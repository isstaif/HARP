#!/usr/bin/env bash
# Run the XAB LoRA microbenchmarks on Siracusa (gvsoc) from inside the deeploy_main container.
#
# Usage (inside the container, from DeeployTest):
#   bash run_xab_tests.sh                      # int8 models on plain Siracusa, L2 and L3, with and without profiling
#   MEM_LEVELS="L2" bash run_xab_tests.sh      # only L2
#   bash run_xab_tests.sh XAB_128x8x8x128      # only some models
#   PLATFORM=redmule bash run_xab_tests.sh     # FP32 models on Siracusa_w_redmule (RedMulE)
#   PLATFORM=siracusa bash run_xab_tests.sh XAB_FP32_128x8x8x128   # FP32 on the cores only, as a baseline
#   QUIET=1 bash run_xab_tests.sh              # hide the runner's output, only write the logs
#   SHOW_WARNINGS=1 bash run_xab_tests.sh      # keep compiler warnings in the live output
#   TIMEOUT=300 bash run_xab_tests.sh          # stop any single run after 300 s (default 600, 0 = never)
#   PROFILE=no bash run_xab_tests.sh           # skip the profiled runs (half the time); PROFILE=only skips the others
#   EXTRA_ARGS="--doublebuffer" bash run_xab_tests.sh   # extra runner flags, e.g. double buffering
#
# PLATFORM=siracusa (default) uses deeployRunner_tiled_siracusa.py (platform "Siracusa");
# PLATFORM=redmule uses testRunner_tiled_siracusa_w_redmule.py (platform "Siracusa_w_redmule").
# RedMulE only takes float32 MatMul/Gemm: the int8 XAB models still run on the cores there,
# so PLATFORM=redmule defaults to the XAB_FP32* models (made by generate_xab_fp32.py).
#
# For each run it prints the total runtime (from the run without profiling, which is the reliable one)
# and the cycles of each step (from the run with --profileMicrobenchmark). For the RedMulE platform it
# also counts the RedMulE kernel calls in the generated Network.c, to confirm RedMulE was used.
# Logs go to xab_logs/<platform>/<memlevel>_<noprof|prof>/<model>.log
set -u
cd "$(dirname "$0")"

PLATFORM="${PLATFORM:-siracusa}"
case "$PLATFORM" in
  siracusa) RUNNER=deeployRunner_tiled_siracusa.py;        TESTDIR=TEST_SIRACUSA
            DEFAULT_MODELS="XAB_128x8x8x128 XAB_512x8x8x128 XAB_128x8x8x512 XAB" ;;
  redmule)  RUNNER=testRunner_tiled_siracusa_w_redmule.py; TESTDIR=TEST_SIRACUSA_W_REDMULE
            DEFAULT_MODELS="XAB_FP32_128x8x8x128 XAB_FP32_512x8x8x128 XAB_FP32_128x8x8x512 XAB_FP32" ;;
  *) echo "PLATFORM must be siracusa or redmule, got '$PLATFORM'" >&2; exit 2 ;;
esac
# RedMulE needs a gvsoc with the light_redmule model (runwangdl/gvsoc); the image's default gvsoc
# has none and RedMulE kernels hang on it. REDMULE_GVSOC points at that build.
if [ "$PLATFORM" = redmule ]; then
  export GVSOC_INSTALL_DIR="${REDMULE_GVSOC:-/app/install/gvsoc_redmule}"
  [ -x "$GVSOC_INSTALL_DIR/bin/gvsoc" ] || { echo "No gvsoc at $GVSOC_INSTALL_DIR (set REDMULE_GVSOC)" >&2; exit 2; }
fi
MODELS="${*:-$DEFAULT_MODELS}"
MEM_LEVELS="${MEM_LEVELS:-L2 L3}"
CORES="${CORES:-8}"
L1="${L1:-128000}"
L2="${L2:-2000000}"
LOGROOT="${LOGROOT:-xab_logs}/$PLATFORM"

strip() { sed 's/\x1b\[[0-9;]*m//g'; }

# Drop compiler/tool warnings from the live output: each "...: warning: ..." line, the indented
# source and caret lines clang prints under it, "In file included from" lines and "N warnings generated."
# Set SHOW_WARNINGS=1 to keep them. The log files always keep the full, unfiltered output.
nowarn() {
  if [ "${SHOW_WARNINGS:-0}" = 1 ]; then cat; return; fi
  # -Wconstant-conversion is always kept: it flags generated constants that overflow their type
  # (e.g. a tile size of 437 stored as int8_t), which makes kernels loop forever.
  awk '{
    s = $0; gsub(/\x1b\[[0-9;]*m/, "", s)
    if (s ~ /-Wconstant-conversion/) { skip = 0; print; fflush(); keep = 2; next }
    if (keep > 0 && s ~ /^[ \t]|^static /) { keep--; print; fflush(); next }
    keep = 0
    if (s ~ /(^|[^A-Za-z])warning: / || s ~ /^In file included from / || s ~ /^[0-9]+ warnings? generated\./) { skip = 1; next }
    if (skip && s ~ /^[ \t]/) next
    skip = 0; print; fflush()
  }'
}

redmule_calls() {   # number of RedMulE kernel calls in the generated network code
  local f="$TESTDIR/Tests/Models/$1/Network.c"
  [ -f "$f" ] && grep -c "_Redmule(" "$f" || echo "n/a"
}

echo "Platform: $PLATFORM ($RUNNER), cores: $CORES, gvsoc: ${GVSOC_INSTALL_DIR:-?}, models: $MODELS"
for mem in $MEM_LEVELS; do
  for m in $MODELS; do
    case "${PROFILE:-both}" in no) MODES=noprof ;; only) MODES=prof ;; *) MODES="noprof prof" ;; esac
    for mode in $MODES; do
      extra=""; [ "$mode" = prof ] && extra="-v --profileMicrobenchmark"
      dir="$LOGROOT/${mem}_${mode}"; mkdir -p "$dir"; log="$dir/$m.log"
      echo ">>> $m  mem=$mem  $mode"
      # TIMEOUT (seconds, default 600) stops a run that hangs, e.g. a RedMulE kernel waiting
      # forever on a gvsoc build without the RedMulE model. 0 disables it.
      cmd=(timeout --foreground -k 10 "${TIMEOUT:-600}" python "$RUNNER" -t "Tests/Models/$m" --cores "$CORES"
           --l1="$L1" --l2="$L2" --defaultMemLevel="$mem" $extra ${EXTRA_ARGS:-})
      if [ "${QUIET:-0}" = 1 ]; then
        "${cmd[@]}" > "$log" 2>&1
        rc=$?
      else   # show the runner's own output live, and keep a copy in the log
        "${cmd[@]}" 2>&1 | tee "$log" | nowarn
        rc=${PIPESTATUS[0]}
      fi
      status=$(grep -a "PASSED\|FAILED\|Errors:" "$log" | strip | tail -1)
      [ "$rc" = 124 ] && status="TIMED OUT after ${TIMEOUT:-600} s (see $log)"
      [ -z "$status" ] && status="exit code $rc (see $log)"
      echo "    $status"
      [ "$PLATFORM" = redmule ] && echo "    RedMulE kernel calls in Network.c: $(redmule_calls "$m")"
    done
  done
done

echo
echo "================ Summary ($PLATFORM) ================"
for mem in $MEM_LEVELS; do
  for m in $MODELS; do
    np="$LOGROOT/${mem}_noprof/$m.log"; p="$LOGROOT/${mem}_prof/$m.log"
    total=$(grep -a "^Runtime:" "$np" 2>/dev/null | head -1 | awk '{print $2}')
    errs=$(grep -a "^Errors:" "$np" 2>/dev/null | head -1 | strip)
    echo "$m  mem=$mem  total runtime (no profiling): ${total:-n/a} cycles  ${errs}"
    awk '/=== Performance Statistics:/{n=$4} /^Cycles:/{printf "    %-36s %10d\n", n, $2; s+=$2}
         END{if (s) printf "    %-36s %10d\n", "sum of steps", s}' "$p" 2>/dev/null
  done
done
