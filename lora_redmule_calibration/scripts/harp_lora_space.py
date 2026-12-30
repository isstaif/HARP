# List every distinct LoRA projection shape (M rows, d_in, d_out) HARP builds, per model family/variant/dataset.
import sys, collections, json
import os
sys.path.insert(0, os.environ.get("HARP_DIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from models.model_trial import get_model_mobileBERT_LORA, get_model_resnet, get_model_cct
def shapes(model):
    out = collections.Counter()
    for n, d in model.graph.nodes(data=True):
        L = d["layer"]
        if n.endswith("_loraA"):
            B = model.graph.nodes[n[:-1] + "B"]["layer"]
            M, din = L.input_shape; dout = B.output_shape[-1]
            out[(int(M), int(din), int(dout))] += 1
    return out
res = {}
m, SL, _ = get_model_mobileBERT_LORA(num_blocks=24, SL=128, lora_rank=8); res["MobileBERT (SL=128)"] = shapes(m)
for ds, cifar, img in (("cifar", True, 32), ("imagenet", False, 224)):
    for depth in (18, 34, 50, 101, 152):
        m, _, _ = get_model_resnet(depth=depth, IMG=img, num_classes=10, lora_rank=8, cifar=cifar)
        res[f"ResNet{depth} ({ds})"] = shapes(m)
    for v in (2, 4, 6, 7, 14):
        if cifar: k, nc = 3, (2 if v in (2, 4) else 1)
        else: k, nc = 7, 2
        m, SL, _ = get_model_cct(variant=v, IMG=img, num_classes=10, kernel=k, n_conv=nc, lora_rank=8)
        res[f"CCT{v} ({ds})"] = shapes(m)
json.dump({k: [[*s, c] for s, c in v.items()] for k, v in res.items()}, open(sys.argv[1], "w"))
for k, v in res.items():
    print(f"{k:22s} {sum(v.values()):4d} projections, {len(v):2d} shapes: " + ", ".join(f"{M}x{a}->{b}" for (M, a, b) in sorted(v)))
