# Calibrated LoRA model for RedMulE, validated against Deeploy

This folder compares HARP's latency prediction for a **LoRA branch** (A: `d_in → r`, B: `r → d_out`, merged into the analog layer's output) with **measured** latencies of the same computation compiled by Deeploy and simulated on the Siracusa cluster with **RedMulE** (gvsoc). It proposes a **calibrated HARP model** that fits the measurements, and includes everything needed to reproduce them.

- [`harp_lora_redmule.py`](harp_lora_redmule.py): the calibrated model, importable from HARP.
- [`data/`](data): measurements, HARP predictions, the fitted coefficients, the figure and the raw logs.
- [`scripts/`](scripts): model generation, HARP predictions, calibration, result collection and plotting.
- [`deeploy/`](deeploy): container setup, Deeploy patches and the scripts that run the tests.

![Deeploy on RedMulE vs HARP](data/fig_sample.png)

---

## 1. Result in one line

HARP's original LoRA cost is **1.5–10× too low** against Deeploy on RedMulE. The calibrated model

```
T_cal = 1.30 · [ HARP_GEMM(M, d_in → r') + HARP_GEMM(M, r' → d_out) ]  +  0.44 · M·(d_in + 2·d_out)      r' = max(r, 12)
```

predicts all 20 in-range sample points within **±12%**. The mean error is **4.5%**, or **5.0%** when each point is left out of the fit in turn. Coefficients are in [`data/calibration.json`](data/calibration.json).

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

**3. Wide inputs need extra tiling in Deeploy (not yet modelled).** Deeploy's RedMulE tiler **never splits the inner dimension**. For the ResNet 3×3 convs (d_in ≥ 1152), the input can't fit alongside its weights in the 128 KB L1. The tiler then falls back to many small tiles, each paying a fixed setup and transfer cost. HARP's TCDM splitting doesn't behave this way. Example: `16×4608→512` at rank 8 measures 575k cycles, 13.3× the original HARP and 6.8× the calibrated model. These shapes are **outside the fitted range** (d_in ≥ 1000). Deeploy's per-layer tile counts are now recorded (`tiles_A`, `tiles_B`, see §5) so a tiling term can be fitted.

### 2.2 Causes in Deeploy, found and fixed along the way

These inflated earlier comparisons. They are not HARP errors, and the final measurements include the fixes. The milestones are in [`data/deeploy_runs.csv`](data/deeploy_runs.csv).

| Problem | Effect | Fix |
|---|---|---|
| The first runs used the plain `Siracusa` platform (int8 on 8 cores), not RedMulE | 10–29× the HARP prediction | FP32 models on `Siracusa_w_redmule` |
| The image's gvsoc (`pulp-platform/deeploy:main`) has no RedMulE model | RedMulE kernels hang forever | build `runwangdl/gvsoc@35d00d1` (has `light_redmule`), see `deeploy/build_gvsoc_redmule.sh` |
| Tile sizes stored as `int8_t` in the PULP and RedMulE MatMul tile constraints | a tile of 437 became −75 and the kernel looped forever | `uint16_t`, see `deeploy/setup_redmule_container.sh` |
| The RedMulE MatMul kernel zeroes the output on core 0 alone before starting RedMulE | ~16k of B's 17.5k cycles at 128×8×8×128 | zero on all 8 cores, then start RedMulE (patched template) |
| The merge `Add` ran on the cores after B | ~9.6k cycles at 128 columns | fuse B + merge into one `Gemm` with C = `analog_base`; RedMulE computes X·W + C |

Effect of the last two on the totals: 128×8×8×128 went from 56.6k (first RedMulE run) to 41.9k (parallel zeroing) to **22.0k** (fused). Double buffering (`--doublebuffer`) helps only shapes that need many L1 tiles: −28% to −35% for the 512-output models, 0% for the 16-row ones. The sweep uses single buffering.

### 2.3 A caveat about per-layer profiling on RedMulE

`--profileMicrobenchmark` reads per-layer cycle counters on core 0. On RedMulE, core 0 **waits on RedMulE's `REG_WAIT` register without counting cycles**, so those per-layer numbers only show core 0's setup, not RedMulE's compute. They stay at about 1.1–6k cycles whatever the rank. **All conclusions here use only the real totals from runs without profiling.** With profiling on, the total (`Runtime`) is also wrong, because the profiling resets the same counter.

## 3. The calibrated model

[`harp_lora_redmule.py`](harp_lora_redmule.py) (run with HARP's environment, from the HARP root):

```bash
python lora_redmule_calibration/harp_lora_redmule.py 128 128 128 8
```

```python
from lora_redmule_calibration.harp_lora_redmule import lora_latency
lora_latency(M=128, d_in=128, d_out=128, r=8)
# {'total_cycles': 38686, 'compute_cycles': 17075, 'data_cycles': 21611, 'total_ms': 0.0774,
#  'original_harp_cycles': 11020, 'in_range': True}
```

| Term | Value | Meaning |
|---|---|---|
| α | 1.30 | scales HARP's FP16 RedMulE GEMM predictor to Deeploy's FP32 RedMulE |
| r′ = max(r, 12) | 12 | RedMulE compute-array height (gvsoc `light_redmule` `ce_height`) |
| β | 0.44 cycles/element | moving the FP32 input, `analog_base` and output between L2 and L1 (≈ 9.1 B/cycle) |
| merge | — | none: in the fused form RedMulE adds `analog_base` itself |

It reuses HARP's own `CostModel.PMCA_cost` and `LayerSplitter`, so it inherits HARP's GEMM predictor and TCDM splitting. `in_range` is `False` for d_in ≥ 1000, where the value is a lower bound (see §2.1, point 3).

**Fit set:** the first 22-point sample (`SAMPLE_1` in [`scripts/sweep_points.py`](scripts/sweep_points.py)), of which 20 have d_in < 1000. The points in `SAMPLE_2` and the rest of the 84-point design space were **not** used for fitting and serve as the test.

## 4. Data

| File | Content |
|---|---|
| `data/results_sample.csv` | the 22 sample points: measured total (cycles, no profiling), HARP original and calibrated predictions, ratios |
| `data/harp_predictions.csv` | HARP's prediction for all 84 design-space points (A, B, merge, total, TCDM splits; padded-rank GEMM costs and elements moved, used by the calibration) |
| `data/harp_calibrated.csv` | the calibrated prediction for all 84 points (compute and data parts, in-range flag) |
| `data/calibration.json` | α, β, r_min, fit statistics |
| `data/harp_lora_space.json` | every LoRA projection shape HARP builds for MobileBERT, ResNet18–152 and CCT2–14 (CIFAR and ImageNet), with counts |
| `data/deeploy_runs.csv` | one row per Deeploy run across all milestones (int8 on the cores, FP32 on the cores, RedMulE before and after the fixes, double buffering, the sweep sample) |
| `data/logs/deeploy_logs.tar.gz` | the raw Deeploy logs behind `deeploy_runs.csv`, the gvsoc build log, the RedMulE smoke test and generated `Network.c` files |
| `data/fig_sample.pdf`, `.png` | the figure above |

**Design space:** 14 shapes × ranks {2, 4, 8, 16, 32, 64} = 84 points: MobileBERT (SL = 128), CCT2/4/6/7 on CIFAR, and ResNet18/34 on CIFAR (both depths use the same LoRA shapes). One shape (`1024×576→64`) needs L3; all others run from L2. **Measured so far: the 22-point sample** (all passed, 0 errors).

## 5. Reproducing the Deeploy measurements

### Requirements
- A Deeploy container with **TrainDeeploy** (`github.com/runwangdl/TrainDeeploy`, branch `feat/redmule`). The measurements used image `ghcr.io/pulp-platform/deeploy:main` with TrainDeeploy checked out at `/app/DeeployGit/TrainDeeploy`, as container `deeploy_main`. Override with `CONTAINER` / `DEEPLOY_TEST` / `DEEPLOY_ROOT`.
- `sudo docker` on the host.
- On the host: Python with `onnx`, `numpy` (and `onnxruntime` for checking) to generate models, and HARP's environment (`harp/`) for predictions, calibration and plotting.

### Steps

```bash
cd lora_redmule_calibration
```

1. **Build the RedMulE gvsoc in the container** (~3 min). It installs `g++` and build tools in the container, clones `runwangdl/gvsoc@35d00d1` and installs to `/app/install/gvsoc_redmule`. The existing gvsoc is left alone.
   ```bash
   bash deeploy/build_gvsoc_redmule.sh
   ```
2. **Apply the Deeploy patches** (both `int8_t → uint16_t` tile-size fixes and the parallel-zeroing RedMulE template; backups as `.orig`, undo with `... undo`). The PULP fix is also in `deeploy/patches/0001-pulp-matmul-tile-size-uint16.patch` as a git patch.
   ```bash
   bash deeploy/setup_redmule_container.sh
   ```
3. **Generate the fused LoRA models** (`MatMul` + `Gemm` with C = `analog_base`), checked against their reference outputs, into `build/models`:
   ```bash
   python scripts/generate_sweep.py sample      # or: all
   ```
4. **Run them on RedMulE** (resumable; `PROFILE=no` gives the reliable totals and halves the time). Results, logs and Deeploy's tile counts go to `build/sweep_sample/`:
   ```bash
   PROFILE=no bash deeploy/run_xab_sweep.sh sample
   ```
   `deeploy/run_xab_tests.sh` is the in-container runner. It can also be used directly inside the container, e.g. `PLATFORM=redmule MEM_LEVELS=L2 bash run_xab_tests.sh <models>`. Its options are documented at the top of the file.

### Recomputing HARP's side (HARP's environment, from this folder)
```bash
python scripts/harp_predict.py                                   # -> data/harp_predictions.csv (~3 min)
python scripts/calibrate.py fit data/results_sample.csv data/harp_predictions.csv data/calibration.json
python scripts/calibrate.py apply data/harp_predictions.csv data/calibration.json data/harp_calibrated.csv
python scripts/plot_sample.py data/results_sample.csv            # -> data/fig_sample.pdf/png
python scripts/harp_lora_space.py data/harp_lora_space.json      # list of HARP's LoRA shapes
```
`scripts/collect.py` (called by `run_xab_sweep.sh`) combines the logs, HARP's predictions and the tile counts into `results.csv`. `scripts/summarize_logs.py` rebuilds `data/deeploy_runs.csv` from the extracted log archive.

## 6. Limitations and open points

- **FP32 vs FP16.** Deeploy's RedMulE kernels are FP32 and HARP models FP16; α absorbs the difference for the shapes measured.
- **Wide inputs (d_in ≥ 1152) aren't covered** (§2.1, point 3). `SAMPLE_2` in `sweep_points.py` adds all five wide ResNet shapes at ranks 2, 8, 16 and 64, plus 4 held-out narrow points, with tile counts recorded. Fitting a tiling term is the next step.
- **Only the 22-point sample has been measured.** The fitted coefficients come from those points alone. The held-out points (`SAMPLE_2`, the other 62 design-space points) have not been run yet.
- **Single buffering.** The model reflects single-buffered L1 tiling; double buffering reduces the data-movement term for multi-tile shapes.
- **Sources.** TrainDeeploy `feat/redmule` (container checkout; its exact commit wasn't recorded, the branch tip when analysed was `6711cc4`); gvsoc `runwangdl/gvsoc@35d00d1` with `gvsoc-pulp@371772c` ("Add Redmule to Siracusa"); HARP branch `LORA` at `9f526a0`. The original int8 XAB test models (`XAB`, `XAB_128x8x8x128`, …) are in the Deeploy working tree under `DeeployTest/Tests/Models/` and aren't copied here.
