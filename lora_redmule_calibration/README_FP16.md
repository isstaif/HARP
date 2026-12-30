# FP16: LoRA on RedMulE, Deeploy vs HARP

This is the FP16 half of the comparison (overview: [README.md](README.md); FP32: [README_FP32.md](README_FP32.md)). TrainDeeploy's RedMulE support is FP32 only; an FP16 path was added to it (§2) so the LoRA projections run in **FP16, HARP's own precision**, and HARP's FP16 RedMulE predictor can be compared with measurements directly. The comparison between the two precisions is in [README.md](README.md).

![Deeploy FP16 on RedMulE vs HARP](data/fig_fp16.png)

## 1. Result

All 44 sample points run in FP16. HARP's original prediction is **up to 11× too low** over them (measured ÷ predicted 0.99–11.1, mean error 56%): on narrow shapes 5–6.6× too low at rank 2 and right at rank 64 (1.00–1.14×), so it is missing data movement, not compute. The FP16 calibration

```
T_cal = 0.79 · [ HARP_GEMM(M, d_in → r') + HARP_GEMM(M, r' → d_out) ]      compute, r' = max(r, 12)
      + 0.28 · [ M·(d_in + 2·d_out) + d_in·r + r·d_out ]                     L2 ↔ L1 data movement, incl. the LoRA weights
      + 5.17 · (tiles_A − 1)·d_in                                           per extra L1 tile of A
      + 0.35 · (col_tiles_A − 1)·M·d_in                                     input reloaded for each column tile of A
```

with Deeploy's tiling of A (tiles_A = row tiles × column tiles) from an emulation of its RedMulE tiler (§5), has a **mean error of 7.1% over all 44 points** (7.6% leave-one-out), with **all 44 within ±25%** (measured ÷ model 0.88–1.32; [`data/calibration_fp16.json`](data/calibration_fp16.json)). On the 20 wide-input ResNet18/34 points it is 9.7% (max 24%), against 17.2% (max 62%) for the previous FP16 form, which had the FP32 terms and a tile estimate (§5). The compute factor α = 0.79 means HARP's FP16 RedMulE predictor is about 25% above gvsoc's FP16 RedMulE compute.

## 2. The FP16 path in Deeploy

TrainDeeploy's RedMulE bindings, kernels and C types are FP32 only, but the gvsoc `light_redmule` model has an FP16 mode (compute mode 3, 2-byte elements). [`deeploy/setup_fp16_redmule.sh`](deeploy/setup_fp16_redmule.sh) adds an FP16 path ([`deeploy/patches/fp16/`](deeploy/patches/fp16), 8 files, paths relative to the TrainDeeploy checkout):

| Change | File(s) |
|---|---|
| `typedef __fp16 float16_t`: a storage type; RedMulE computes on it, the cores only move it and convert to float to compare outputs (the toolchain's `rv32imf_xpulpv2` has no FP16 arithmetic) | `TargetLibraries/PULPOpen/inc/types.h` |
| FP16 RedMulE kernels `Gemm_fp16_fp16_fp16_fp16_Redmule` and `MatMul_fp16_fp16_fp16_Redmule`: TrainDeeploy's RedMulE register interface with compute mode 3 (register `0x1C`) | `TargetLibraries/PULPOpen/src/Matmul_fp16_Redmule.c` (new), `inc/kernel/Matmul.h` |
| FP16 `MatMul` and `Gemm` bindings, placed before the existing ones (FP16-exact values would otherwise also match the FP32 bindings) | `Deeploy/Targets/Redmule/Bindings.py` |
| the parallel-zeroing RedMulE template made generic in the element type; Gemm pointer casts follow the element width | `Deeploy/Targets/Redmule/Templates/MatmulTemplate.py`, `GEMMTemplate.py` |
| FP16 outputs compared as floats, with a 1e-3 absolute or relative tolerance | `DeeployTest/testUtils/codeGenerate.py`, `DeeployTest/Platforms/Siracusa/src/deeploytest.c` |

With the patch installed, the generated code uses `float16_t` throughout and two `Gemm_fp16_…_Redmule` calls per projection. The patch keeps TrainDeeploy's existing bindings and output check, and the run script reruns an FP32 regression model to confirm that (21,961 cycles, unchanged).

## 3. The FP16 models

[`scripts/generate_sweep_fp16.py`](scripts/generate_sweep_fp16.py) writes `XAB_H_*` models: one fused LoRA projection each (A: `MatMul(lora_in, W_down)`; B + merge: `Gemm(lora_down, W_up, C = analog_base)`, which RedMulE computes as X·W + C), with every value exactly representable in FP16 and not in bfloat16, so Deeploy types them `float16_t`. Their expected outputs **reproduce the gvsoc model's FP16 arithmetic bit for bit**: FP32 intermediates, conversion to FP16 by truncation, and its accumulation order.

The models use **positive data in [0.1, 1]** (weights scaled by 1/√d): gvsoc's float → FP16 conversion corrupts values below the FP16 normal range (≈ 6.1e-5), which signed data hits now and then (§6). With positive data no partial sum enters that range. Simulated timing doesn't depend on the values.

## 4. Results

All 44 sample points, single buffering, L2 ([`data/results_fp16_sample.csv`](data/results_fp16_sample.csv); Deeploy's tile counts in [`data/tiles_fp16_sample.txt`](data/tiles_fp16_sample.txt)). Ratios are measured ÷ predicted.

Rank sweeps and narrow shapes (`SAMPLE_1`):

| Point | Measured | HARP original | Measured ÷ original | Measured ÷ calibrated |
|---|---|---|---|---|
| MobileBERT Q/K/O 128×128→128, r = 2 / 8 / 64 | 24.5k / 25.8k / 70.6k | 4.7k / 11.0k / 70.6k | 5.25 / 2.34 / 1.00 | 0.97–1.03 over all ranks |
| CCT2/4 64×128→128, r = 2 / 8 / 64 | 13.9k / 14.9k / 40.8k | 2.8k / 5.9k / 35.8k | 5.04 / 2.51 / 1.14 | 1.05–1.16 |
| CCT6/7 256×256→256, r = 2 / 8 / 64 | 92.4k / 99.8k / 289.6k | 14.1k / 39.6k / 286.2k | 6.57 / 2.52 / 1.01 | 0.94–1.01 |
| MobileBERT V 128×512→128, r = 8 | 60.3k | 24.2k | 2.49 | 1.04 |
| ResNet 256×576→128, r = 8 | 124.7k | 50.9k | 2.45 | 0.99 |

Wide-input ResNet shapes and held-out points (`SAMPLE_2`, plus the two rank-8 wide points of `SAMPLE_1`), each cell: measured, Deeploy's L1 tiles for A, measured ÷ original / measured ÷ calibrated:

| Shape | Rank 2 | Rank 8 | Rank 16 | Rank 64 |
|---|---|---|---|---|
| 16×4608→512 | 69.8k, 2, 9.2 / 0.88 | 141.0k, 4, 3.3 / 1.04 | 944.0k, **32**, 11.1 / 1.07 | 3118.6k, **96**, 9.3 / 1.12 |
| 16×2304→512 | 37.8k, 1, 7.8 / 1.21 | 42.7k, 1, 3.2 / 1.19 | 60.3k, 2, 2.4 / 1.02 | 240.6k, 6, 2.5 / 0.90 |
| 64×2304→256 | 131.0k, 4, 9.1 / 0.93 | 146.3k, 4, 3.2 / 1.01 | 168.4k, 6, 1.9 / 0.88 | 875.7k, 24, 2.5 / 0.96 |
| 64×1152→256 | 62.7k, 2, 7.0 / 0.95 | 67.5k, 2, 2.6 / 0.99 | 75.1k, 2, 1.5 / 0.93 | 340.6k, 8, 1.8 / 1.24 |
| 256×1152→128 | 209.3k, 6, 7.8 / 0.88 | 236.6k, 8, 2.6 / 0.94 | 261.5k, 8, 1.5 / 0.91 | 1279.6k, 32, 1.8 / 1.32 |

| Held-out narrow point | Measured | Measured ÷ original | Measured ÷ calibrated |
|---|---|---|---|
| MobileBERT V 128×512→128, r = 2 | 56.9k | 7.06 | 1.00 |
| MobileBERT V 128×512→128, r = 64 | 174.2k | 0.99 | 0.96 |
| ResNet 256×64→128, r = 8 | 41.4k | 2.65 | 1.06 |
| ResNet 16×256→512, r = 8 | 14.1k | 2.90 | 1.22 |

What the measurements show:
- **Compute grows with rank more slowly than HARP predicts.** A linear fit in rank gives 0.76k cycles per rank step against HARP's 1.07k (MobileBERT Q/K/O; 0.44k vs 0.53k for CCT2/4, 3.23k vs 4.39k for CCT6/7). Hence **α < 1** (0.79).
- **Data movement is missing from HARP.** The measured cost has a rank-independent offset of 0.36–0.40 cycles per element of the input, `analog_base` and output (MobileBERT Q/K/O 17.7k cycles for 49k elements, CCT2/4 9.9k for 24.6k, CCT6/7 70.2k for 197k). That is why HARP is 5–6.6× too low at rank 2 and right at rank 64. Hence **β = 0.28 cycles/element** (≈ 7.1 B/cycle), charged to the input, `analog_base`, the output and the LoRA weights: for small M (`16×…` shapes) the weights are a large part of the traffic.
- **Wide inputs need extra L1 tiles** (figure, bottom row: the five wide-input ResNet18/34 shapes, the 3×3 convolutions; ResNet18 and ResNet34 have the same LoRA shapes on CIFAR). Deeploy's RedMulE tiler never splits the inner dimension d_in, so wide inputs and high ranks are cut into several tiles, each with its own setup and transfers. Deeploy's tiler also fills L1 as far as it can: for `16×4608→512` at ranks 16 and 64 one row of the input (9 KB) and a 12-column weight slice (110 KB) already fill L1, so it cuts the input into single rows and the weights into 12-column slices (32 and 96 tiles). Each column tile reloads the whole input, hence the reload term. With the tiling emulated, the model follows all 20 wide-input points within 0.88–1.32×.

### Memory: HARP's model vs Deeploy's allocation

Deeploy's FP16 allocation from code generation only (`PRECISION=fp16 deeploy/run_deeploy_memory.sh`, §7), for all 84 design-space points (the 40 outside the sample have no FP16 latency measurement), compared with HARP's memory model as it is (FP16 elements) by [`scripts/mem_compare.py`](scripts/mem_compare.py) `--fp16` ([`data/memory_compare_fp16.csv`](data/memory_compare_fp16.csv)); figure in [README.md](README.md) (Memory in both precisions).

| HARP split count for A vs Deeploy's L1 tiles | Equal | Within 1.5× | Median Deeploy ÷ HARP |
|---|---|---|---|
| all 84 points | **66 / 84** | **81** | **1.00** |
| the 44 sample points | 36 / 44 | 42 | 1.00 |

- At the 44 sample points the tile counts from code generation are identical to those of the FP16 runs.
- **The 3 outliers** are `16×4608→512` at ranks 16, 32 and 64: Deeploy 32, 48 and 96 tiles, HARP 8, 16 and 32. The FP16 latency model now emulates this tiling (§5); rank 32 isn't in the latency sample.
- **L1:** at the 57 points whose largest LoRA layer exceeds L1, Deeploy fills 65–100% of it; at the other 27 it allocates about the layer's footprint (median 1.13×). 5 points go over the 128,000 bytes, by 20–60 bytes (tile tables not counted).
- **L2:** 0.67–0.98× (median 0.86×) of all LoRA tensors; all 84 points fit in 2 MB, including `1024×576→64` (1.3–1.5 MB), which needs L3 in FP32.

## 5. The FP16 calibration

The model reuses HARP's own `CostModel.PMCA_cost` (the GEMM predictor) and `LayerSplitter`, and adds the terms above.

**Deeploy's tiling of A, emulated.** `deeploy_tiles_A` in [`harp_lora_redmule.py`](harp_lora_redmule.py) follows TrainDeeploy's RedMulE MatMul tiler (`Deeploy/Targets/Redmule/TileConstraints/MatmulTileConstraint.py` on `feat/redmule`, and its solver objective in `TilingExtension`): d_in is never split; the performance hints are applied in order and each is kept only if a tiling still fits L1 (all r columns in one tile; a row tile that is a multiple of 16, or all rows when M < 16; a column tile that is a multiple of 12, or all columns when r < 12); among the tilings left the solver takes the one that fills L1 most. It reproduces Deeploy's tile count for A at **all 162 points** with code generation (78 FP32, 84 FP16; [`data/memory_compare.csv`](data/memory_compare.csv), [`data/memory_compare_fp16.csv`](data/memory_compare_fp16.csv)), with no Deeploy run needed.

Fitted in stages:
1. **α, β** on the 20 `SAMPLE_1` points with d_in < 1000: mean error 4.7%, max 13.7%, leave-one-out 5.0% (original HARP 47% on the same points).
2. **Held-out test** on the 4 narrow `SAMPLE_2` points, not used for α, β: 1.00×, 0.96×, 1.06× and 1.22× (mean error 7.1%).
3. **γ = 5.17 and γ_x = 0.35** on all 44 points with α, β fixed, minimising **relative** error.

| | Original HARP | Previous FP16 form (FP32 terms, tiles estimated in half of L1) | **FP16 calibrated** |
|---|---|---|---|
| α, β, γ (, γ_x) | — | 0.84, 0.28, 1.81 | 0.79, 0.28, 5.17, 0.35 |
| Mean error, all 44 | 56% | 11.4% (leave-one-out 12.0%) | **7.1%** (leave-one-out 7.6%) |
| Max error | — | 62% | 24% |
| Within ±25% | — | 37 / 44 | **44 / 44** |
| Mean error (max), 20 wide-input points | — | 17.2% (62%) | **9.7%** (24%) |

The gain comes from the tiling, not from more freedom: with Deeploy's own tile counts the previous form reaches 10.1% (max 30%); emulating the tiler gives the same counts without Deeploy, and the weight and reload terms remove the remaining rank-64 and small-M errors. The largest remaining errors are `256×1152→128` and `64×1152→256` at rank 64 (1.32× and 1.24×) and the `16×…` shapes at ranks 2–8 (up to 1.22×). The previous form's fit is kept in `calibration_fp16.json` under `previous_form`.

Usage: `lora_latency(M, d_in, d_out, r, precision="fp16")` in [`harp_lora_redmule.py`](harp_lora_redmule.py), or `python lora_redmule_calibration/harp_lora_redmule.py 128 128 128 8 fp16` from the HARP root (24,919 cycles for that point; measured 25,776). Pass `tiles_A=` to override the emulated tile count.

## 6. Caveats specific to FP16

- **An artifact in the FP16 output check.** Every FP16 run reports exactly one mismatch: output index 0, "expected 117.4375, actual −512", identical in all 44 models. 117.4375 isn't the expected value of any of them (e.g. 5.14, 3.24, 23.34), so the check reads element 0 from the wrong place; it is not a RedMulE error. All other outputs (8,191–65,535 per model) match the bit-exact emulation. The cause is not found; timing is unaffected. The run script accepts up to 4 mismatching elements in the smoke test for this reason.
- **gvsoc's FP16 arithmetic truncates** instead of rounding, so long FP16 sums drift (up to 49% from a correctly rounded result at d_in = 4608). **It also corrupts values below the FP16 normal range** (≈ 6.1e-5) in its float → FP16 conversion; with signed random data about 1 output in 500 came out as garbage (e.g. −494 instead of 1.27). Hence the positive test data (§3).
- **The FP16 path is a patch** to TrainDeeploy, not part of it, and FP16 timing relies on gvsoc's FP16 RedMulE model; how well it matches silicon wasn't checked.
- **Per-layer profiling is wrong on RedMulE**: core 0 waits on RedMulE without counting cycles, and profiling also corrupts the total. All results come from runs without profiling.

## 7. The Deeploy container

### What it is
| Item | Value |
|---|---|
| Image | `ghcr.io/pulp-platform/deeploy:main` (Ubuntu 22.04), digest `sha256:ae244974…` (image built 2026-02-05), run as container **`deeploy_main`** (created 2026-08-27) |
| Deeploy | **TrainDeeploy** (`github.com/runwangdl/TrainDeeploy`), branch `feat/redmule` at **`6711cc4`** (detached), checked out at `/app/DeeployGit/TrainDeeploy` and installed editable (`pip install -e`, package `deeploy-pulp` 0.2.1, Python 3.10); submodule `pulp-trainlib` at `6f0831a` (branch `tile-cost-model`, not the commit TrainDeeploy records); tests in `/app/DeeployGit/TrainDeeploy/DeeployTest` |
| Platform | `Siracusa_w_redmule`, 8 cluster cores |
| Runner | `testRunner_tiled_siracusa_w_redmule.py` (tiled), driven by [`deeploy/run_xab_tests.sh`](deeploy/run_xab_tests.sh) with `PLATFORM=redmule` |
| Toolchain | LLVM `clang-15` at `/app/install/llvm/bin/clang`, `-march=rv32imf_xpulpv2`; FP16 as the storage type `__fp16` |
| Simulator | gvsoc, target `siracusa`. The image's `/app/install/gvsoc` has **no RedMulE model**; the runs use `/app/install/gvsoc_redmule`, built from `runwangdl/gvsoc@35d00d1` (with `gvsoc-pulp@371772c`, "Add Redmule to Siracusa"; RedMulE: 12×4 compute elements, 3-stage pipeline; FP16 is compute mode 3 with 2-byte elements). The runner finds it through `GVSOC_INSTALL_DIR`, set by `run_xab_tests.sh` from `REDMULE_GVSOC` |
| Memory settings | `--l1=128000 --l2=2000000 --defaultMemLevel=L2`, `--memAllocStrategy=MiniMalloc --searchStrategy=random-max` (runner defaults), single buffering |
| Run settings | no profiling, 900 s limit per run, results from the runner's `Runtime:` (cluster cycles) and `Errors:` lines |
| Access | `sudo docker` on the host (the scripts call `sudo docker exec/cp`) |

### Creating the container
Same as for FP32: `bash deeploy/create_container.sh` pulls the image, creates `deeploy_main` and checks out and installs TrainDeeploy at the commits above; details in [README_FP32.md](README_FP32.md) §6.

### Changes made inside the container, in order
1. **RedMulE gvsoc** ([`deeploy/build_gvsoc_redmule.sh`](deeploy/build_gvsoc_redmule.sh), ~3 min): installs `g++ build-essential pkg-config python3-dev ninja-build` with apt (the image only has `gcc`), clones `runwangdl/gvsoc@35d00d1` with submodules into `/app/toolchain_redmule/gvsoc`, builds only the `siracusa` target and installs to `/app/install/gvsoc_redmule`, reusing the image's `/app/install/{xtl,xsimd,xtensor}` headers. The existing gvsoc is left alone.
2. **Base RedMulE patches** ([`deeploy/setup_redmule_container.sh`](deeploy/setup_redmule_container.sh), backups `<file>.orig`, `undo` restores them): tile sizes `int8_t` → `uint16_t` in the PULP and RedMulE MatMul tile constraints (a tile of 437 otherwise became −75 and the kernel looped forever), and the RedMulE MatMul template that zeroes the output on all 8 cores before starting RedMulE. The FP16 patch builds on this template.
3. **FP16 path** ([`deeploy/setup_fp16_redmule.sh`](deeploy/setup_fp16_redmule.sh)):
   - **preflight**: compiles a small `__fp16` test with the container's clang (`/app/install/llvm/bin/clang --target=riscv32-unknown-elf -march=rv32imf_xpulpv2`), and checks the md5 of all 7 files it replaces against the versions it was written for. If either fails, nothing is changed;
   - **install**: backs up each replaced file once as `<file>.orig_fp16`, copies the 7 patched files and the new `src/Matmul_fp16_Redmule.c`;
   - **undo**: `bash deeploy/setup_fp16_redmule.sh undo` restores the backups and removes the new kernel file.

Settings: `CONTAINER`, `DEEPLOY_ROOT` (setup), `DEEPLOY_TEST`, `GVSOC`, `MODELS_DIR`, `FP32_MODELS_DIR`, `OUT`, `PYTHON`, `TIMEOUT` (run).

### Running the FP16 measurements
From this folder (host Python with `onnx`, `numpy`; HARP's environment for the analysis):

```bash
bash deeploy/create_container.sh                      # 0. the container and TrainDeeploy
bash deeploy/build_gvsoc_redmule.sh                   # 1. RedMulE gvsoc
bash deeploy/setup_redmule_container.sh               # 2. base RedMulE patches
bash deeploy/setup_fp16_redmule.sh                    # 3. FP16 path
python scripts/generate_sweep_fp16.py sample          # the 44 FP16 models -> build/models_fp16
python scripts/generate_sweep.py sample               # the regression model the run script reruns
bash deeploy/run_fp16_sample.sh sample                # -> build/fp16_sample (resumable)
python scripts/compare_fp16.py build/fp16_sample/xab_logs_fp16/redmule/L2_noprof build/fp16_sample/tiles_fp16.txt
```

[`deeploy/run_fp16_sample.sh`](deeploy/run_fp16_sample.sh) (`sample1`, `sample2`, `sample` or `smoke`):
1. copies the FP16 models, the regression model and `run_xab_tests.sh` into the container;
2. smoke test `XAB_H_M64_128x8x8x128`, plus the regression model, and reports whether the generated code uses `float16_t` and `Gemm_fp16_…_Redmule`; skipped once it has passed;
3. runs the FP16 points with `PLATFORM=redmule MEM_LEVELS=L2 PROFILE=no TIMEOUT=900` (logs in the container under `xab_logs_fp16/`), skipping points with a finished log;
4. copies the logs back and records Deeploy's per-layer L1 tile counts from each generated `Network.c` (`tiles_fp16.txt`).

Memory comparison (code generation only, a few minutes):
```bash
python scripts/generate_sweep_fp16.py all                                # all 84 FP16 models (the 44 above unchanged)
PRECISION=fp16 bash deeploy/run_deeploy_memory.sh                        # -> build/memory_fp16/summary.txt
python scripts/mem_compare.py --fp16 build/memory_fp16/summary.txt      # HARP's environment -> data/memory_compare_fp16.csv
```

[`scripts/compare_fp16.py`](scripts/compare_fp16.py) turns the logs into `data/results_fp16_sample.csv`, fits `data/calibration_fp16.json` and draws `data/fig_fp16.pdf/png`; without arguments it redoes the fit and the figure from the CSV. The data reproduces exactly from the archived logs.

**Compiler warnings**: every FP16 constant in the generated C files produces a `double` → `float16_t` conversion warning, so the raw FP16 logs are large (699 MB for the 44 points). `run_xab_tests.sh` hides warning blocks in its live output; the archived logs have them removed (§8).

## 8. FP16 data

| File | Content |
|---|---|
| `data/results_fp16_sample.csv` | the 44 points: measured total, Deeploy's L1 tile counts, HARP original and FP16-calibrated predictions, the model's tile and column-tile counts for A, the output-check mismatch per run |
| `data/memory_compare_fp16.csv` | HARP's memory model (FP16) vs Deeploy's FP16 allocation and tile counts, all 84 points (§4) |
| `data/logs/deeploy_memory_fp16_summary.txt` | Deeploy's FP16 memory report and tile counts per point, from code generation only |
| `data/tiles_fp16_sample.txt` | Deeploy's per-layer L1 tile counts of the FP16 runs |
| `data/calibration_fp16.json` | α, β, γ, γ_x, the model form (`tile_model: deeploy`), fit statistics including the held-out test, and the previous form's fit (`previous_form`) |
| `data/fig_fp16.pdf`, `.png` | the figure above: (a–c) rank sweeps of MobileBERT Q/K/O and the two CCT shapes, (d) predicted vs measured for all 44 points, (e) measured ÷ calibrated against Deeploy's tile count, (f–j) rank sweeps (2, 8, 16, 64) of the five wide-input ResNet18/34 shapes |
| `data/logs/deeploy_fp16_logs.tar.gz` | the FP16 run logs (44 points plus the smoke/regression runs), the console output and the tile counts. Compiler warning blocks are removed; each log ends with a note of how many were removed |

Shared: `data/harp_predictions.csv` (HARP's prediction and the calibration features for all 84 points; [README.md](README.md)).

## 9. Limitations

- **Tiling terms.** γ and γ_x are fitted on the points they're evaluated on (leave-one-out 7.6%). The tiler emulation is checked against Deeploy's tile counts, not its tile shapes, and follows TrainDeeploy at `6711cc4`; a change to Deeploy's tiler needs it updated.
- **Output check.** One artifact mismatch per run (§6).
- **Simulator.** FP16 timing relies on gvsoc's FP16 RedMulE model, which truncates and mishandles very small values; not checked against silicon.
- **Sample only.** The 44 sample points; the other 40 design-space points have no FP16 measurement.
