# Calibrated LoRA model for RedMulE, validated against Deeploy

This folder compares HARP's latency prediction for a **LoRA branch** (A: `d_in → r`, B: `r → d_out`, merged into the analog layer's output) with **measured** latencies of the same computation compiled by Deeploy and simulated on the Siracusa cluster with **RedMulE** (gvsoc). It proposes a **calibrated HARP model** that fits the measurements, and includes everything needed to reproduce them.

The analysis is split by number format, each with its own results, figure, data and Deeploy container details:

| | [README_FP32.md](README_FP32.md) | [README_FP16.md](README_FP16.md) |
|---|---|---|
| Deeploy | TrainDeeploy's own RedMulE kernels (FP32), with three fixes | plus an FP16 path added to TrainDeeploy (8-file patch) |
| Points measured | 39 of the 44-point sample (5 didn't finish) | all 44 |
| Original HARP | 1.5–29× too low, mean error 75% | 5–6.6× too low at rank 2, right at rank 64; mean error 56% |
| Calibrated HARP | `1.30·GEMM + 0.44·M(d_in+2d_out) + 1.78·(tiles_A−1)·d_in`: **13.5%** | `0.79·GEMM + 0.28·[M(d_in+2d_out) + weights] + 5.17·(tiles_A−1)·d_in + 0.35·(col_tiles_A−1)·M·d_in`, Deeploy's tiling emulated: **7.1%**, all 44 within ±25% |
| Also | HARP-vs-Deeploy memory comparison (84 points) | — |

Common to both: HARP's original LoRA cost leaves out the **data movement** between L2 and L1 (a rank-independent offset), and Deeploy's RedMulE tiler never splits the inner dimension, so wide inputs need many **L1 tiles**. The comparison between the two precisions is in [FP16 vs FP32](#fp16-vs-fp32) below.

| FP32 | FP16 |
|---|---|
| ![FP32](data/fig_sample.png) | ![FP16](data/fig_fp16.png) |

## FP16 vs FP32

The same 44 sample points ran in both precisions; 39 have both measurements (the other 5, `64×2304→256` at rank 64 and `256×1152→128` at all ranks, have no FP32 result: 3 FP32 simulations hit the time limit and 2 were not run). [`scripts/compare_precisions.py`](scripts/compare_precisions.py) combines the two per-mode results into [`data/fp16_vs_fp32.csv`](data/fp16_vs_fp32.csv), [`data/fp16_vs_fp32_summary.json`](data/fp16_vs_fp32_summary.json) and the figure below.

![FP16 vs FP32 on RedMulE](data/fig_fp16_vs_fp32.png)

- **FP16 runs at a median 0.63× the FP32 cycles** over the 39 points (range 0.07–0.82). On the rank sweeps it is a steady 0.63–0.69 (MobileBERT Q/K/O), 0.68–0.77 (CCT2/4) and 0.63–0.65 (CCT6/7).
- **Compute:** the cost per rank step is 0.70× (MobileBERT Q/K/O, 0.76k vs 1.09k cycles), 0.82× (CCT2/4) and 0.63× (CCT6/7) of FP32. Fitted in the same form (the FP32 terms; `previous_form` in `calibration_fp16.json`), HARP's FP16 GEMM predictor is scaled by α = 0.84 in FP16 and 1.30 in FP32, so precision accounts for about **1.56×** of RedMulE compute, and the FP32 factor 1.30 is mostly the cost of FP32 rather than a modelling error in HARP's predictor.
- **Data movement:** the rank-independent offset (intercept of a linear fit in rank, minus HARP's) is 0.36–0.40 cycles per element in FP16 and 0.57–0.66 in FP32, and β (same form) is 0.28 vs 0.44 cycles/element. Half the bytes cost about **0.6×**, not 0.5×: part of each transfer is a fixed cost.
- **Tiling:** where FP32 needs many tiles, FP16 gains much more than half (panel d). The d_in = 2304 shapes at ranks 16–64 need 2–6 tiles for A in FP16 against 32–128 in FP32, and run at **0.07–0.11×** the FP32 latency. The over-tiling reappears in FP16 for `16×4608→512` at ranks 16 and 64 (32 and 96 tiles): an FP16 row of 4608 has the same byte size as an FP32 row of 2304. In the same form the γ terms are close (1.81 FP16, 1.78 FP32) because the tile estimate already accounts for the element size. The emulation of Deeploy's tiler (`deeploy_tiles_A`) reproduces the tile counts of both precisions; so far only the FP16 calibration uses it.

### Memory in both precisions

[`scripts/plot_memory.py`](scripts/plot_memory.py) compares HARP's memory model with Deeploy's allocation from code generation for all 84 design-space points, each precision against HARP sized in that precision ([README_FP32.md](README_FP32.md) §4, [README_FP16.md](README_FP16.md) §4). In FP32 the 6 points of `1024×576→64` run from L3 and are left out (78 points); in FP16 they fit in L2 (1.3–1.5 MB) and are drawn hollow. Statistics, also on the 78 shared points and on the 44 sample points, in [`data/memory_summary.json`](data/memory_summary.json).

![HARP's memory model vs Deeploy's allocation, FP32 and FP16](data/fig_memory.png)

- **Tiles for A (a, d):** on the 78 points both precisions have in L2, HARP's split count equals Deeploy's tile count at 48 in FP32 and 64 in FP16 (71 and 75 within 1.5×; median ratio 1.00 in both; 66 of all 84 in FP16). Deeploy over-tiles the shapes whose input rows are 9 KB, d_in = 2304 in FP32 and d_in = 4608 in FP16, at ranks 16–64 (up to 4× HARP's count), plus `128×128→128` at rank 64 in FP32 (2 vs 1). The 44 sample points over-represent these shapes: there the match is 22 of 44 in FP32 and 36 of 44 in FP16.
- **L1 (b, e):** where HARP's largest layer doesn't fit in L1, Deeploy fills L1 with the largest tiles that fit (86–106% in FP32, 65–100% in FP16); where it fits, Deeploy allocates about the layer's footprint (median 1.19× in FP32, 1.13× in FP16). Deeploy goes over the 128,000-byte L1 at 18 FP32 points (up to 105.5%) and at 5 FP16 points (by 20–60 bytes), because it doesn't count its tile tables.
- **L2 (c, f):** HARP has no L2 model for digital LoRA layers. Deeploy's L2 is 0.67–0.98× (median 0.85× in FP32, 0.86× in FP16) of all LoRA tensors: buffers are reused once dead, and FP16 halves the bytes.

## Folder layout

- [`harp_lora_redmule.py`](harp_lora_redmule.py): the calibrated model, importable from HARP, both precisions.
- [`data/`](data): measurements, HARP predictions, fitted coefficients (`calibration.json`, `calibration_fp16.json`), figures and logs.
- [`scripts/`](scripts): model generation, HARP predictions, calibration, result collection, plotting and graph validation.
- [`deeploy/`](deeploy): container setup, Deeploy patches (`patches/`, `patches/fp16/`) and the scripts that run the tests.
- `build/` (not tracked): generated models and run outputs.

## Using the calibrated model

From the HARP root, with HARP's environment:

```bash
python lora_redmule_calibration/harp_lora_redmule.py 128 128 128 8          # FP32
python lora_redmule_calibration/harp_lora_redmule.py 128 128 128 8 fp16     # FP16
```

```python
from lora_redmule_calibration.harp_lora_redmule import lora_latency
lora_latency(M=128, d_in=128, d_out=128, r=8)
# {'total_cycles': 38913, 'compute_cycles': 17075, 'data_cycles': 21611, 'tiling_cycles': 227, 'tiles_A': 2,
#  'total_ms': 0.0778, 'original_harp_cycles': 11020, 'precision': 'fp32', 'tiling_modelled': True}
lora_latency(M=128, d_in=128, d_out=128, r=8, precision="fp16")   # 24,919 cycles (measured 25,776)
lora_latency(M=16, d_in=4608, d_out=512, r=8, tiles_A=18)         # with Deeploy's own tile count
```

It reuses HARP's own `CostModel.PMCA_cost` and `LayerSplitter`, so it inherits HARP's GEMM predictor and TCDM splitting. The FP16 calibration also emulates Deeploy's RedMulE tiler (`deeploy_tiles_A`, which reproduces Deeploy's tile count for A at all 162 points with code generation) to cost the L1 tiling of A; see [README_FP16.md](README_FP16.md) §5. HARP's own `fp_precision` setting (`nodes/accelerator_config.py`) changes only memory and DMA sizing, not its latency predictors; see [README_FP32.md](README_FP32.md) §4.

### In HARP's CLI (`--lora_cost`)

`main.py --lora_cost calibrated_fp16` costs the LoRA branches with the FP16 calibration and everything else with HARP's own models (default `--lora_cost harp`: HARP's models everywhere, unchanged):

```bash
python main.py --model ResNet18 --dataset cifar10 --lora_rank 8 --lora_cost calibrated_fp16
python main.py --model MobileBERT --lora_rank 8 --lora_cost calibrated_fp16
```

- **Only LoRA nodes.** The three nodes `_add_lora` builds per adapted layer (`…_loraA`, `…_loraB`, merge `…_lora`, marked `lora` and given a `lora_role`) get the calibrated cost; analog layers, attention, layernorm, GELU, other GEMMs and residuals keep HARP's models. In digital-only CCT runs the converted `gemm`/`LoRAresidual` layers are not LoRA nodes and keep HARP's cost too; the latency cache key includes the LoRA role, so they never share a cached value with a LoRA node of the same shape.
- **Per node.** `lora_node_cycles` (`harp_lora_redmule.py`) divides the calibrated branch cost: A gets the compute of A, the input and `W_down` transfers and the tiling of A; B the compute of B and the `W_up` transfer; the merge the `analog_base` read and the output write. The three add up to `lora_latency()` for the same projection.
- **RedMulE only, not split.** Calibrated LoRA nodes run on `PMCA_RED` (the run stops if the configuration has none) and skip HARP's TCDM splitter, since the calibration already includes Deeploy's L1 tiling.
- **Run name.** Outputs get the suffix `_calibrated_fp16`, so they never overwrite the default run's.
- **Checked:** with `--lora_cost harp` the full output of 8 configurations (MobileBERT, ResNet18/34, CCT2/7, with and without LoRA, pipelining and digital-only) is identical to before the change, apart from `main.py` line numbers in warnings and the printed `LORA_COST` option; the chunked one (`--lora_chunk True --pipe_type inter_layer --chunk_opt True`) is identical with a fixed `PYTHONHASHSEED` (it varies slightly from run to run without one, before and after the change, at the same total latency); with `calibrated_fp16` every LoRA node's scheduled duration equals its calibrated cost (MobileBERT 288, ResNet18 57, CCT7 84 nodes) and every other node's cost equals the default run's. Layers that run after LoRA nodes on the same unit can start later, as the LoRA durations change.
- **Limits.** The calibration was measured on unchunked projections; with `--lora_chunk` each chunk is costed with its own rows, which wasn't measured.

## Design space and sample

**Design space:** the LoRA projections HARP builds for MobileBERT (SL = 128), CCT2/4/6/7 on CIFAR and ResNet18/34 on CIFAR (both depths use the same LoRA shapes): 14 shapes × ranks {2, 4, 8, 16, 32, 64} = 84 points ([`scripts/sweep_points.py`](scripts/sweep_points.py); every shape HARP builds is listed in [`data/harp_lora_space.json`](data/harp_lora_space.json)). One shape (`1024×576→64`) needs L3; all others run from L2.

**Measured: the 44-point sample**, in both precisions:
- `SAMPLE_1` (22 points): rank sweeps for MobileBERT Q/K/O, CCT2/4 and CCT6/7, plus four rank-8 shapes. The calibrations' α and β are fitted on its 20 narrow points.
- `SAMPLE_2` (22 points): all five wide-input ResNet shapes (d_in ≥ 1152) at ranks 2, 8, 16 and 64, plus four held-out narrow points that test α and β.

Each point is one fused LoRA projection: A as `MatMul(lora_in, W_down)` and B + merge as `Gemm(lora_down, W_up, C = analog_base)` on RedMulE, which computes X·W + C. Measured totals come from runs without profiling (per-layer profiling is wrong on RedMulE, [README_FP32.md](README_FP32.md) §2.3).

## HARP's graph vs Deeploy's graph

The comparison is only meaningful if both sides model the same computation. [`scripts/validate_graphs.py`](scripts/validate_graphs.py) builds the LoRA branch **with HARP's own graph builder** (`models.model_trial._add_lora`, the code HARP uses for MobileBERT, CCT and ResNet) and compares it with **the ONNX model Deeploy compiled**, for every design-space point. [`scripts/plot_graphs.py`](scripts/plot_graphs.py) draws the side-by-side figure for one point. The FP16 models use the same graphs with FP16-exact values.

![HARP graph vs Deeploy graph](data/fig_graphs.png)

| HARP graph | Deeploy graph (fused) | What is compared |
|---|---|---|
| layer input x `(M, d_in)` | graph input `lora_in [M×d_in]` | shape |
| `fc_base` ("fc", analog ACIM layer) output | graph input `analog_base [M×d_out]` (computed by the analog layer, outside Deeploy) | shape |
| A, "gemm" `(M, d_in) → (M, r)` | `MatMul(lora_in, W_down [d_in×r])` on RedMulE | shapes, MACs, edge x → A |
| B, "gemm" `(M, r) → (M, d_out)` | `Gemm(·, W_up [r×d_out], C = analog_base)`, α = β = 1, on RedMulE (Z = X·W + Y) | shapes, MACs, edge A → B |
| merge, "LoRAresidual": fc_base + B | (inside the same `Gemm`, through C) | element ops, edge fc_base → merge |

Checks, all **84 / 84 pass** ([`data/graph_validation.csv`](data/graph_validation.csv); both graphs per point in [`data/graph_pairs.json`](data/graph_pairs.json)):

| Check | Meaning |
|---|---|
| structure | one-to-one node mapping (A ↔ MatMul, B + merge ↔ Gemm with C) with the same edges |
| shapes | every tensor shape agrees: input, both weights, intermediate, analog output, result |
| work | HARP's MACs / element ops equal the ONNX graph's (A: M·d_in·r, B: M·r·d_out, merge: M·d_out) |
| data | the elements the calibrated model charges for data movement, M·(d_in + 2·d_out), equal the ONNX graph's input + output elements |
| numerics | HARP's semantics, base + (x·W_down)·W_up, computed with the ONNX model's own weights, matches the reference output Deeploy checked against and onnxruntime (max abs difference 2.0e-6) |
| identity | the models regenerated by `generate_sweep.py` are the ones Deeploy ran: the ONNX file and the array contents hash equal to [`data/models_manifest.csv`](data/models_manifest.csv), recorded from Deeploy's copies |
| coverage | the shape occurs in HARP's real model graphs ([`data/harp_lora_space.json`](data/harp_lora_space.json)) |

Deeploy's generated code confirms the mapping onto the accelerator: every run reports 2 RedMulE kernel calls per projection, one for A and one for the fused B + merge. The unfused form (`MatMul` → `MatMul` → `Add`, used in the earlier `XAB_FP32*` runs) maps node for node onto HARP's three nodes; the fused form is what the sweeps and the model use.

To rerun (needs `onnx`, `onnxruntime`, `numpy` and `networkx`, no other HARP dependency):
```bash
python scripts/generate_sweep.py all                              # -> build/models
python scripts/validate_graphs.py                                 # -> data/graph_validation.csv, data/graph_pairs.json
python scripts/plot_graphs.py                                     # -> data/fig_graphs.pdf/png
python scripts/validate_graphs.py --manifest <models Deeploy ran> # rewrite data/models_manifest.csv
```

## Shared data

| File | Content |
|---|---|
| `data/harp_predictions.csv` | HARP's prediction for all 84 design-space points (A, B, merge, total, TCDM splits; padded-rank GEMM costs and elements moved, used by both calibrations). `python scripts/harp_predict.py` (~3 min) |
| `data/harp_lora_space.json` | every LoRA projection shape HARP builds for MobileBERT, ResNet18–152 and CCT2–14 (CIFAR and ImageNet), with counts. `python scripts/harp_lora_space.py data/harp_lora_space.json` |
| `data/graph_validation.csv`, `data/graph_pairs.json`, `data/fig_graphs.pdf/png` | the graph comparison above |
| `data/models_manifest.csv` | content hashes of the 84 FP32 models Deeploy ran |
| `data/fig_memory.pdf/png`, `data/memory_summary.json` | the memory figure above and its statistics; `python scripts/plot_memory.py` (from `data/memory_compare.csv` and `data/memory_compare_fp16.csv`) |
| `data/fp16_vs_fp32.csv`, `data/fp16_vs_fp32_summary.json`, `data/fig_fp16_vs_fp32.pdf/png` | the FP16-vs-FP32 comparison above: per point FP16 and FP32 totals, their ratio and the tile counts for A in both (for the 5 points without an FP32 result, the FP32 tile counts come from Deeploy's generated code); rank-sweep fits and calibration coefficients side by side. `python scripts/compare_precisions.py` (after both per-mode analyses) |

The per-precision data files are listed in [README_FP32.md](README_FP32.md) §7 and [README_FP16.md](README_FP16.md) §8.

## Requirements and sources

- **Deeploy container** with TrainDeeploy, created by [`deeploy/create_container.sh`](deeploy/create_container.sh) and set up by the other scripts in [`deeploy/`](deeploy); details in [README_FP32.md](README_FP32.md) §6 (creating the container, gvsoc build, FP32 patches) and [README_FP16.md](README_FP16.md) §7 (FP16 patch). `sudo docker` on the host.
- **Host**: Python with `onnx`, `numpy` (and `onnxruntime` for checking) to generate models; HARP's environment (`harp/`) for predictions, calibration and plots.
- **Sources**: TrainDeeploy `feat/redmule` at `6711cc4` (with `pulp-trainlib` at `6f0831a`); gvsoc `runwangdl/gvsoc@35d00d1` with `gvsoc-pulp@371772c` ("Add Redmule to Siracusa"); HARP branch `LORA` at `9f526a0`. The original int8 XAB test models (`XAB`, `XAB_128x8x8x128`, …) are in the Deeploy working tree under `DeeployTest/Tests/Models/` and aren't copied here.
