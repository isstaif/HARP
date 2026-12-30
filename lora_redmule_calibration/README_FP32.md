# FP32: LoRA on RedMulE, Deeploy vs HARP

This is the FP32 half of the comparison (overview: [README.md](README.md); FP16: [README_FP16.md](README_FP16.md)). TrainDeeploy's RedMulE kernels are FP32, so these are the measurements Deeploy produces without changes to its number format. HARP's RedMulE predictor models FP16; the calibration below absorbs the difference. The comparison between the two precisions is in [README.md](README.md).

![Deeploy on RedMulE (FP32) vs HARP](data/fig_sample.png)

## 1. Result

Against Deeploy on RedMulE in FP32, HARP's original LoRA cost is **1.5–29× too low** (mean error 75% over the 39 measured points). The calibrated model

```
T_cal = 1.30 · [ HARP_GEMM(M, d_in → r') + HARP_GEMM(M, r' → d_out) ]      compute, r' = max(r, 12)
      + 0.44 · M·(d_in + 2·d_out)                                           L2 ↔ L1 data movement
      + 1.78 · (tiles_A − 1)·d_in                                           extra L1 tiles of A
```

has a **mean error of 13.5%** over the same 39 points (15.8% when each point is left out of the γ fit in turn), with 31 of 39 within ±25%. On the first 20 sample points with narrow inputs it stays within **0.93–1.12×**. Coefficients and fit statistics are in [`data/calibration.json`](data/calibration.json).

The bottom row (f–j) shows the five wide-input ResNet18/34 shapes (the 3×3 convolutions; ResNet18 and ResNet34 have the same LoRA shapes on CIFAR) across rank. The model follows them up to rank 8 and on `16×4608→512` at all ranks (0.69–0.97×), but the d_in = 2304 shapes jump at rank 16, where Deeploy cuts A into 32–128 L1 tiles, and stay **3.4–3.6× above the model** (`16×2304→512` at ranks 16 and 64, `64×2304→256` at rank 16; §4). `256×1152→128` has no FP32 result at any rank and `64×2304→256` none at rank 64 (§5).

## 2. Why HARP's original model diverges from Deeploy

### 2.1 Causes in HARP's model (what the calibration corrects)

**1. HARP leaves out data movement.** HARP's LoRA cost is only its PMCA/RedMulE GEMM predictor for A and B plus an elementwise merge. It assumes the operands are already in L1 (TCDM). Deeploy has to move the FP32 input, `analog_base` and output between L2 and L1 for every projection. That shows up as a **constant offset per shape that doesn't depend on rank**:

| Shape (M × d_in → d_out) | Offset (measured − HARP, linear fit across ranks) | FP32 elements moved |
|---|---|---|
| CCT2/4, 64×128→128 | 16k cycles | 24.6k |
| MobileBERT Q/K/O, 128×128→128 | 30k cycles | 49k |
| CCT6/7, 256×256→256 | 112k cycles | 197k |

That's about **0.4–0.6 cycles per FP32 element**, roughly 7–9 B/cycle, consistent with DMA transfers. It's why the gap is largest at low rank (7–10× at rank 2), where compute is small, and shrinks at high rank (about 1.5× at rank 64).

**2. Compute grows with rank at the right rate, but with a floor and a different number format.** Deeploy's cost grows with rank almost exactly as fast as HARP's:

| Shape | Deeploy fit | HARP fit | Slope ratio |
|---|---|---|---|
| MobileBERT Q/K/O | 32.6k + 1.09k·r | 2.5k + 1.07k·r | 1.02 |
| CCT2/4 | 17.9k + 0.54k·r | 1.7k + 0.53k·r | 1.01 |
| CCT6/7 | 116.9k + 5.08k·r | 4.5k + 4.39k·r | 1.16 |

Two differences remain:
- **Precision:** HARP's predictor models FP16 on RedMulE; Deeploy runs FP32 on RedMulE. The factor α = 1.30 absorbs this.
- **Array height:** RedMulE's compute grid is 12 units high, so ranks below 12 leave part of it idle and cost stops falling below about r = 12. HARP scales cost linearly all the way down. Padding the rank to r′ = max(r, 12) fixes this. Padding to 1, 4, 8, 12 and 16 was compared, and 12 (the hardware value) fits best.

**3. Wide inputs and high ranks need many L1 tiles in Deeploy.** Deeploy's RedMulE tiler **never splits the inner dimension**. When the input rows can't fit next to their weight slice in the 128 KB L1, A is cut into many small tiles, each paying its own setup and transfers. This happens for the ResNet 3×3 convs (d_in ≥ 1152) and, at high rank, for narrower inputs too (MobileBERT V at rank 64 needs 18 tiles). HARP's TCDM splitting doesn't behave this way. The error of the two-term model tracks **Deeploy's tile count for A**, not d_in itself. Every point with 1–3 tiles was within about ±12%; with 18–132 tiles it was 1.5–15× too low. The third term charges γ·d_in cycles per extra tile:
- **tiles_A is estimated without Deeploy** (`estimate_tiles_A`): the fewest tiles such that one tile, holding m input rows, an o-column weight slice and the m×o output with d_in unsplit, fits in half of L1. It tracks Deeploy's real tile counts with a log correlation of 0.96.
- Using Deeploy's own tile count instead (from the generated `Network.c`, recorded in [`data/tiles_sample.txt`](data/tiles_sample.txt)) lowers the mean error to about 10%.
- Three points stay **3.4–3.6× too low**: `16×2304→512` at ranks 16 and 64, and `64×2304→256` at rank 16. They cost more per tile than the model assumes; §4 shows Deeploy tiles them 3–4× more than memory requires.

### 2.2 Causes in Deeploy, found and fixed along the way

These inflated earlier comparisons. They are not HARP errors, and the final measurements include the fixes. The milestones are in [`data/deeploy_runs.csv`](data/deeploy_runs.csv).

| Problem | Effect | Fix |
|---|---|---|
| The first runs used the plain `Siracusa` platform (int8 on 8 cores), not RedMulE | 10–29× the HARP prediction | FP32 models on `Siracusa_w_redmule` |
| The image's gvsoc (`pulp-platform/deeploy:main`) has no RedMulE model | RedMulE kernels hang forever | build `runwangdl/gvsoc@35d00d1` (has `light_redmule`), §6 |
| Tile sizes stored as `int8_t` in the PULP and RedMulE MatMul tile constraints | a tile of 437 became −75 and the kernel looped forever | `uint16_t`, §6 |
| The RedMulE MatMul kernel zeroes the output on core 0 alone before starting RedMulE | ~16k of B's 17.5k cycles at 128×8×8×128 | zero on all 8 cores, then start RedMulE (patched template, §6) |
| The merge `Add` ran on the cores after B | ~9.6k cycles at 128 columns | fuse B + merge into one `Gemm` with C = `analog_base`; RedMulE computes X·W + C |

Effect of the last two on the totals: 128×8×8×128 went from 56.6k (first RedMulE run) to 41.9k (parallel zeroing) to **22.0k** (fused). Double buffering (`--doublebuffer`) helps only shapes that need many L1 tiles: −28% to −35% for the 512-output models, 0% for the 16-row ones. The sweep uses single buffering.

### 2.3 A caveat about per-layer profiling on RedMulE

`--profileMicrobenchmark` reads per-layer cycle counters on core 0. On RedMulE, core 0 **waits on RedMulE's `REG_WAIT` register without counting cycles**, so those per-layer numbers only show core 0's setup, not RedMulE's compute. They stay at about 1.1–6k cycles whatever the rank. **All conclusions here use only the real totals from runs without profiling.** With profiling on, the total (`Runtime`) is also wrong, because the profiling resets the same counter.

## 3. The FP32 calibration

| Term | Value | Meaning |
|---|---|---|
| α | 1.30 | scales HARP's FP16 RedMulE GEMM predictor to Deeploy's FP32 RedMulE |
| r′ = max(r, 12) | 12 | RedMulE compute-array height (gvsoc `light_redmule` `ce_height`) |
| β | 0.44 cycles/element | moving the FP32 input, `analog_base` and output between L2 and L1 (≈ 9.1 B/cycle) |
| γ | 1.78 cycles per extra tile per input channel | Deeploy's L1 tiling of A, which never splits d_in |
| merge | — | none: in the fused form RedMulE adds `analog_base` itself |

It reuses HARP's own `CostModel.PMCA_cost` and `LayerSplitter`, so it inherits HARP's GEMM predictor and TCDM splitting. Usage: `lora_latency(M, d_in, d_out, r)` in [`harp_lora_redmule.py`](harp_lora_redmule.py) (FP32 is the default; see [README.md](README.md)).

**Fitting is staged** so each term has data that pins it down:
1. α and β on the first sample (`SAMPLE_1` in [`scripts/sweep_points.py`](scripts/sweep_points.py)), using its 20 points with d_in < 1000, which need 1–3 tiles.
2. γ on all 39 measured points, with α and β held fixed (plain least squares; a relative-error fit gives γ = 1.65 and 13.1%, almost the same).

The second sample (`SAMPLE_2`) was **not** used for α and β, so its narrow points test them: MobileBERT V rank 2 (0.92×), `256×64→128` (1.07×), `16×256→512` (1.33×); MobileBERT V at rank 64 (18 tiles) needs γ. The tiling term is fitted on the same points it's evaluated on; leave-one-out (15.8%) is its only out-of-sample check. The 40 design-space points outside the sample would be a true test.

## 4. Memory: HARP's model vs Deeploy's allocation

[`scripts/mem_compare.py`](scripts/mem_compare.py) compares HARP's memory model (`MemoryEstimator` footprint per LoRA layer and `LayerSplitter` pieces to fit the 128 KB TCDM) with Deeploy's FP32 allocation from code generation only ([`deeploy/run_deeploy_memory.sh`](deeploy/run_deeploy_memory.sh): L1/L2/L3 bytes and per-layer L1 tile counts), for all 84 design-space points ([`data/memory_compare.csv`](data/memory_compare.csv)). The figure of this comparison, beside the FP16 one, is in [README.md](README.md) (Memory in both precisions).

| HARP split count for A | Equal to Deeploy's tiles | Within 1.5× | Deeploy uses more | Median Deeploy ÷ HARP |
|---|---|---|---|---|
| as HARP sizes it (FP16) | 28 / 78 | 38 | 40 | 2.00 |
| sized in FP32 (`fp_precision = 32`) | **48 / 78** | **71** | 7 | **1.00** |

- **HARP's memory model matches Deeploy's tiling once the precision matches.** HARP sizes tensors with `fp_precision = 16` (`nodes/accelerator_config.py`, `PMCA_TILE_CONFIG` and `PMCA_RED_TILE_CONFIG`); setting it to 32 makes the split counts follow FP32. That setting changes memory and DMA sizing only; HARP's latency predictors stay FP16.
- **The 7 outliers** are `16×2304→512` and `64×2304→256` at ranks 16–64 (Deeploy 3–4× HARP's count, e.g. 384 vs 128 tiles) and `128×128→128` at rank 64 (2 vs 1). They are the same points the latency model underestimates (§2.1): their extra latency comes from Deeploy's tiler choosing more tiles than memory requires.
- **Deeploy's L1 usage is not a requirement**: 69 of 78 points use 110–135 KB of the 128 KB, because the tiler takes the largest tiles that fit. **18 points exceed L1 capacity (up to 105.5%)**: the tiler fills L1 with data and does not count its own tile tables (`numTiles`, tile sizes, up to 7.3 KB), which it also places in L1.
- **L2**: HARP has no L2 model for digital LoRA layers. Deeploy's L2 is 0.67–0.98× (median 0.85×) of the FP32 tensor total, because buffers are reused once dead; all 78 L2 points fit in 2 MB. The 6 points of `1024×576→64` run from L3 (2.6–2.8 MB) with a 123 KB L2 staging buffer.

## 5. Measured points

The 44-point sample (definition in [README.md](README.md)). FP32 status:
- 39 passed, 0 errors;
- 3 didn't finish simulating (`sim_incomplete`): `64×2304→256` at rank 64 and `256×1152→128` at rank 2 hit the 15-minute limit; `256×1152→128` at rank 8 was stopped by hand;
- 2 weren't run: `256×1152→128` at ranks 16 and 64.

All 84 points were compiled for the memory comparison (§4).

## 6. The Deeploy container

### What it is
| Item | Value |
|---|---|
| Image | `ghcr.io/pulp-platform/deeploy:main` (Ubuntu 22.04), digest `sha256:ae244974…` (image built 2026-02-05), run as container **`deeploy_main`** (created 2026-08-27). Recreating it from scratch with the steps below was tested: same commits, same cycle counts (FP16 smoke 14,917, FP32 regression 21,961) and same tile counts as the original |
| Deeploy | **TrainDeeploy** (`github.com/runwangdl/TrainDeeploy`), branch `feat/redmule` at **`6711cc4`** (detached), checked out at `/app/DeeployGit/TrainDeeploy` and installed editable (`pip install -e`, package `deeploy-pulp` 0.2.1, Python 3.10); submodule `pulp-trainlib` at `6f0831a` (branch `tile-cost-model`, not the commit TrainDeeploy records); tests in `/app/DeeployGit/TrainDeeploy/DeeployTest` |
| Platform | `Siracusa_w_redmule` (RedMulE engine first, PULP cluster engine for the rest), 8 cluster cores |
| Runner | `testRunner_tiled_siracusa_w_redmule.py` (tiled), driven by [`deeploy/run_xab_tests.sh`](deeploy/run_xab_tests.sh) with `PLATFORM=redmule` |
| Toolchain | LLVM `clang-15` at `/app/install/llvm/bin/clang`, `-march=rv32imf_xpulpv2` |
| Simulator | gvsoc, target `siracusa`. The image's `/app/install/gvsoc` has **no RedMulE model** (RedMulE kernels hang on it); the runs use `/app/install/gvsoc_redmule`, built from `runwangdl/gvsoc@35d00d1` (with `gvsoc-pulp@371772c`, "Add Redmule to Siracusa"; RedMulE: 12×4 compute elements, 3-stage pipeline, FP32 elements). The runner finds it through `GVSOC_INSTALL_DIR`, which `run_xab_tests.sh` sets from `REDMULE_GVSOC` |
| Memory settings | `--l1=128000 --l2=2000000 --defaultMemLevel=L2` (`L3` for `1024×576→64`), `--memAllocStrategy=MiniMalloc --searchStrategy=random-max` (runner defaults), single buffering |
| Run settings | no profiling (`PROFILE=no`), 900 s limit per run (`TIMEOUT`), results from the runner's `Runtime:` (cluster cycles) and `Errors:` lines |
| Access | `sudo docker` on the host (the scripts call `sudo docker exec/cp`) |

Settings are overridable in the scripts: `CONTAINER`, `DEEPLOY_ROOT`, `DEEPLOY_TEST`, `GVSOC`, `MODELS_DIR`, `OUT`, `PYTHON`.

### Creating the container
[`deeploy/create_container.sh`](deeploy/create_container.sh) recreates the container as it was used here, from the host:

```bash
bash deeploy/create_container.sh          # pull the image, create deeploy_main, check out and install TrainDeeploy
bash deeploy/create_container.sh check    # print the TrainDeeploy and pulp-trainlib commits, the Deeploy package path, clang and gvsoc
```

Step by step, it:
1. pulls the image by the digest used here (`ghcr.io/pulp-platform/deeploy@sha256:ae244974ada24932c14e99f73f30d5d6714a70905c799fab396ba84cc6100f4d`; set `IMAGE=ghcr.io/pulp-platform/deeploy:main` for the current one);
2. creates the container: `sudo docker run -dit --name deeploy_main <image> /bin/bash` (working directory `/app`, bridge network, not privileged). The original also mounted the host's Deeploy checkout at `/app/Deeploy` (`MOUNT=<folder>`); the scripts don't use it, they copy files with `docker cp`;
3. clones `github.com/runwangdl/TrainDeeploy` into `/app/DeeployGit/TrainDeeploy`, checks out `6711cc41e176d09f6dd3c052f0673e2dbcdf2ec9` (the tip of `feat/redmule` when measured) and its submodules, and moves `TargetLibraries/PULPOpen/third_party/pulp-trainlib` to `6f0831ae6e15535c2b850d9252bbc6e2d342b79d`, the commit it was at during the measurements;
4. installs it with `pip install -e .`, so `import Deeploy` resolves to `/app/DeeployGit/TrainDeeploy/Deeploy`.

It refuses to touch an existing container of the same name (`CONTAINER=<name>` for another one). The image already contains everything else the runs use: LLVM (`/app/install/llvm`), the PULP SDK, MiniMalloc and the stock gvsoc (`GVSOC_INSTALL_DIR=/app/install/gvsoc`, without RedMulE). After it, continue with the RedMulE gvsoc build and the patches below.

### Changes made inside the container
1. **RedMulE gvsoc** ([`deeploy/build_gvsoc_redmule.sh`](deeploy/build_gvsoc_redmule.sh), ~3 min): installs `g++ build-essential pkg-config python3-dev ninja-build` with apt (the image only has `gcc`), clones `runwangdl/gvsoc@35d00d1` with submodules into `/app/toolchain_redmule/gvsoc`, builds only the `siracusa` target and installs to `/app/install/gvsoc_redmule`. It reuses the image's `/app/install/{xtl,xsimd,xtensor}` headers. The existing gvsoc is left alone.
2. **Deeploy patches** ([`deeploy/setup_redmule_container.sh`](deeploy/setup_redmule_container.sh), backups as `<file>.orig`, `undo` restores them):
   - `Deeploy/Targets/PULPOpen/TileConstraints/MatMulTileConstraint.py` and `Deeploy/Targets/Redmule/TileConstraints/MatmulTileConstraint.py`: tile sizes `int8_t` → `uint16_t` (the PULP fix is also in [`deeploy/patches/0001-pulp-matmul-tile-size-uint16.patch`](deeploy/patches/0001-pulp-matmul-tile-size-uint16.patch));
   - `Deeploy/Targets/Redmule/Templates/MatmulTemplate.py`: parallel zeroing ([`deeploy/patches/redmule_MatmulTemplate_parallel_zeroing.py`](deeploy/patches/redmule_MatmulTemplate_parallel_zeroing.py); the original is kept as `redmule_MatmulTemplate_original.py`); refuses to apply if the container's template differs from the one it was written for.

### Running the FP32 measurements
From this folder (host Python with `onnx`, `numpy`; HARP's environment `harp/` for the HARP side):

```bash
bash deeploy/create_container.sh                  # 0. the container and TrainDeeploy
bash deeploy/build_gvsoc_redmule.sh               # 1. RedMulE gvsoc in the container
bash deeploy/setup_redmule_container.sh           # 2. the three Deeploy patches
python scripts/generate_sweep.py sample           # 3. fused FP32 models -> build/models (or: all)
PROFILE=no bash deeploy/run_xab_sweep.sh sample   # 4. run on RedMulE -> build/sweep_sample (resumable)
```

`run_xab_sweep.sh` copies the models and the runner into the container, runs the L2 points (and the L3 shape at L3), skips points that already have a finished log, copies the logs back, records Deeploy's tile counts from each generated `Network.c` and calls [`scripts/collect.py`](scripts/collect.py) to write `results.csv`. `run_xab_tests.sh` is the in-container runner; it can also be used directly inside the container, e.g. `PLATFORM=redmule MEM_LEVELS=L2 bash run_xab_tests.sh <models>`, with its options documented at the top of the file.

Memory comparison (§4), code generation only, ~10 min:
```bash
python scripts/generate_sweep.py all
bash deeploy/run_deeploy_memory.sh                     # -> build/memory/summary.txt
python scripts/mem_compare.py build/memory/summary.txt # HARP's environment -> data/memory_compare.csv
```

### Recomputing HARP's side (HARP's environment, from this folder)
```bash
python scripts/harp_predict.py                                   # -> data/harp_predictions.csv (~3 min)
python scripts/calibrate.py fit data/results_sample.csv data/harp_predictions.csv data/calibration.json
python scripts/calibrate.py apply data/harp_predictions.csv data/calibration.json data/harp_calibrated.csv
python scripts/plot_sample.py data/results_sample.csv            # -> data/fig_sample.pdf/png
```
`scripts/summarize_logs.py` rebuilds `data/deeploy_runs.csv` from the extracted log archive.

## 7. FP32 data

| File | Content |
|---|---|
| `data/results_sample.csv` | the 44 sample points: measured total (cycles, no profiling), status, Deeploy's tile counts (`tiles_A`, `tiles_B`), HARP original and calibrated predictions and their parts, ratios |
| `data/harp_calibrated.csv` | the FP32-calibrated prediction for all 84 points: total, compute, data movement, tiling, estimated tiles for A |
| `data/calibration.json` | α, β, γ, r_min, the tile-estimate settings and fit statistics |
| `data/tiles_sample.txt` | Deeploy's per-layer L1 tile counts, read from each generated `Network.c` |
| `data/memory_compare.csv` | HARP's memory model vs Deeploy's allocation and tile counts, all 84 points (§4) |
| `data/deeploy_runs.csv` | one row per Deeploy run across all milestones (int8 on the cores, FP32 on the cores, RedMulE before and after the fixes, double buffering, the 44-point sweep sample) |
| `data/logs/deeploy_logs.tar.gz` | the raw Deeploy logs behind `deeploy_runs.csv` (including the sweep's console output and tile counts), the gvsoc build log, the RedMulE smoke test and generated `Network.c` files |
| `data/logs/deeploy_memory_summary.txt` | Deeploy's memory report and tile counts per point, from code generation only |
| `data/fig_sample.pdf`, `.png` | the figure above: (a–c) rank sweeps of MobileBERT Q/K/O and the two CCT shapes, (d) every sampled shape at rank 8, (e) predicted vs measured for all 39 finished points, (f–j) rank sweeps (2, 8, 16, 64) of the five wide-input ResNet18/34 shapes, with ranks that have no FP32 result marked × |

Shared: `data/harp_predictions.csv` (HARP's prediction and the calibration features for all 84 points; [README.md](README.md)).

## 8. Limitations

- **Precision.** Deeploy's RedMulE kernels are FP32 and HARP's predictor models FP16; α absorbs the difference for the shapes measured.
- **Tiling term.** γ is fitted on the points it's evaluated on (leave-one-out 15.8%), and three d_in = 2304 points at rank 16/64 remain 3.4–3.6× too low. `256×1152→128` needs more than 15 minutes of simulation per point in FP32 and has no FP32 measurement.
- **Sample only.** 44 of the 84 design-space points have been run (39 finished). The other 40 haven't been used anywhere and would test the model.
- **Single buffering.** The model reflects single-buffered L1 tiling; double buffering reduces the data-movement term for multi-tile shapes.
