"""The LoRA design-space points for the Deeploy-vs-HARP comparison.

Shapes are the LoRA projections HARP builds (models/model_trial.py) for:
  MobileBERT (SL=128), CCT2/4/6/7 on CIFAR, ResNet18/34 on CIFAR (both depths have the same shapes).
Each shape (M rows, d_in, d_out) is crossed with ranks 2, 4, 8, 16, 32, 64: 14 shapes x 6 ranks = 84 points.

SAMPLE is a quick subset for a first figure: rank sweeps on MobileBERT's Q/K/O projection and on both
CCT CIFAR shapes (CCT2/4, CCT6/7), plus one point per remaining shape family at rank 8.
"""

RANKS = (2, 4, 8, 16, 32, 64)

# (M, d_in, d_out): {model families that use the shape}
SHAPES = {
    (128, 128, 128): "MobileBERT Q/K/O",
    (128, 512, 128): "MobileBERT V",
    (64, 128, 128): "CCT2/4",
    (256, 256, 256): "CCT6/7",
    (16, 256, 512): "ResNet18/34",
    (16, 2304, 512): "ResNet18/34",
    (16, 4608, 512): "ResNet18/34",
    (64, 128, 256): "ResNet18/34",
    (64, 1152, 256): "ResNet18/34",
    (64, 2304, 256): "ResNet18/34",
    (256, 64, 128): "ResNet18/34",
    (256, 576, 128): "ResNet18/34",
    (256, 1152, 128): "ResNet18/34",
    (1024, 576, 64): "ResNet18/34",  # ~3 MB in FP32: does not fit the 2 MB L2, run from L3
}

# Shapes whose FP32 tensors exceed L2; they need --defaultMemLevel=L3.
L3_SHAPES = {(1024, 576, 64)}


def family(shape):
    """MobileBERT, CCT or ResNet."""
    label = SHAPES[shape]
    return next(f for f in ("MobileBERT", "CCT", "ResNet") if label.startswith(f))


def name(M, d_in, d_out, r):
    return f"XAB_SW_M{M}_{d_in}x{r}x{r}x{d_out}"


ALL = [(M, a, b, r) for (M, a, b) in SHAPES for r in RANKS]

# Shapes that get the full rank sweep in the sample: MobileBERT Q/K/O and both CCT CIFAR shapes.
RANK_SWEEP_SHAPES = [(128, 128, 128), (64, 128, 128), (256, 256, 256)]

SAMPLE_1 = sorted(
    {(*s, r) for s in RANK_SWEEP_SHAPES for r in RANKS} | {
        (128, 512, 128, 8),
        (16, 4608, 512, 8),
        (64, 1152, 256, 8),
        (256, 576, 128, 8),
    })

# Second half of the sample (doubles it to 44 points; the calibrated model was fitted on SAMPLE_1 only):
#  - every wide-input ResNet shape (d_in >= 1152, the 3x3 convs) at ranks 2, 8, 16, 64
#  - held-out narrow points to test the calibrated model: MobileBERT V at ranks 2 and 64, two more ResNet shapes
WIDE_SHAPES = [s for s in SHAPES if s[1] >= 1152]
SAMPLE_2 = sorted(
    ({(*s, r) for s in WIDE_SHAPES for r in (2, 8, 16, 64)} | {
        (128, 512, 128, 2),
        (128, 512, 128, 64),
        (256, 64, 128, 8),
        (16, 256, 512, 8),
    }) - set(SAMPLE_1))

SAMPLE = sorted(set(SAMPLE_1) | set(SAMPLE_2))

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    pts = SAMPLE if which == "sample" else ALL
    print(" ".join(name(*p) for p in pts))
