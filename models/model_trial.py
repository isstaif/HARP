#
# Copyright IBM Corp. 2025, 2026
# SPDX-License-Identifier: Apache-2.0
#

import networkx as nx

# ============================================================
# Layer naming assumptions
# ============================================================

# - The first fully connected layer inside each block is always named `fc1`.
# - Fully connected layers that appear before the blocks do not include the
#   suffix `"_b"`.
#   Example: `emb_lin` in MobileBERT
# - Fully connected layers that appear inside or after the blocks may include
#   the suffix `"_bX"`, where X is the block index.
#   Example: `fc5_b0` in NanoGPT


# ============================================================
# Layer size conventions
# ============================================================

# Embedding layer
# Example:
#   Layer("emb_pos", "embedding", (SL,), (768,))
# Convention:
#   input_shape  = (num_rows, _)
#   output_shape = (num_columns,)
# Interpretation:
#   This corresponds to an output of size SL x 768.
#   The layer processes SL tokens, each represented by a vector of size 768.

# Residual layer
# Example:
#   Layer("residual0", "residual", (768,), (768,))
# Convention:
#   input_shape  = (num_rows, _)
#   output_shape = (num_columns,)
# Interpretation:
#   Residual layers perform an element-wise sum between tensors of the same
#   shape, typically over an activation matrix of size SL x 768.

# Fully connected (FC) layer mapped on CIM
# Example:
#   Layer(f"fc1{suf}", "fc", (768,), (2304,))
# Convention:
#   input_shape  = (num_rows, _)
#   output_shape = (num_columns,)
# Interpretation:
#   The FC layer corresponds to a weight matrix of size 768 x 2304 to be mapped
#   on CIM tiles.
#   It receives SL input vectors, each of size 768.
#   Per token, the operation is:
#       (1 x 768) x (768 x 2304) = (1 x 2304)

# Fully connected / GEMM layer mapped on digital accelerators
# Example:
#   Layer(f"gemm1{suf}", "gemm", (SL, 768), (SL, 2304))
# Convention:
#   input_shape  = (num_rows_input, num_columns_input)
#   output_shape = (num_rows_output, num_columns_output)
# Interpretation:
#   This layer performs a matrix multiplication on a digital accelerator:
#       (SL x 768) x (768 x 2304) = (SL x 2304)

# LayerNorm layer --> RMSNorm softmax
# Example:
#   Layer(f"layernorm1{suf}", "layernorm", (SL, 768), (SL, 768))
# Convention:
#   input_shape  = (num_rows, num_columns)
#   output_shape = (num_rows, num_columns)
# Interpretation:
#   Input and output have the same size.
#   LayerNorm is applied to an activation matrix of size SL x 768.

# Attention layer
# Example:
#   Layer(f"atten{suf}", "atten", (SL, 64), (SL, 64 * 12))
# Convention:
#   input_shape  = (num_rows_input, head_dim)
#   output_shape = (num_rows_output, head_dim * num_heads)
# Interpretation:
#   The input shape represents the size of Q, K, and V for one head:
#       (SL x head_dim)
#   The output shape represents the concatenated output of all heads:
#       (SL x hidden_dim)
#   where:
#       hidden_dim = head_dim * num_heads
#   Example:
#       head_dim = 64
#       num_heads = 12
#       hidden_dim = 768

# GeLU layer, element-wise 
# Example:
#   Layer(f"gelu{suf}", "gelu", (SL, 3072), (SL, 3072))
# Convention:
#   input_shape  = (num_rows, num_columns)
#   output_shape = (num_rows, num_columns)
# Interpretation:
#   Input and output have the same size.
#   GeLU is applied element-wise to an activation matrix of size SL x 3072.


class Layer:
    def __init__(self, name, layer_type, input_shape, output_shape, attention_type=None):
        self.name         = name
        self.type         = layer_type
        self.input_shape  = input_shape
        self.output_shape = output_shape
        self.attention_type = attention_type    # None, or "cross"

class Model:
    def __init__(self, name):
        self.name  = name
        self.graph = nx.DiGraph()

    def add_layer(self, layer, depends_on=None):
        self.graph.add_node(layer.name, layer=layer)
        if depends_on:
            for p in depends_on:
                self.graph.add_edge(p, layer.name)

    def get_graph(self):
        return self.graph

def get_model_dumpLayer(num_blocks=1, SL=1, nrow=512, ncol=512):
    dumpLayer = Model("dumpLayer")

    deps = []
    # --- Encoder Blocks ---
        # define all layers in block b
    for b in range(num_blocks):
        suf = f"_b{b}"
        fc1   = Layer(f"fc1{suf}", "fc", (nrow,), (ncol,))
        dumpLayer.add_layer(fc1,   [])

        dumpLayer.add_layer(fc1,   deps)
        deps = [fc1.name]

    return dumpLayer, SL, num_blocks


def get_model_dumpModel(num_blocks=1, SL=1):
    """Small illustrative test model (Fig. 6): each block is 6 FC layers --
    L0,L1,L2 (size 512x128, no dependency) feed L3,L4 (size 128x128), which
    feed L5 (size 640x128); L5 then feeds the next block's L0,L1,L2."""
    dumpModel = Model("dumpModel")

    deps = []
    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        fc0   = Layer(f"fc0{suf}", "fc", (512,), (128,))
        fc1   = Layer(f"fc1{suf}", "fc", (512,), (128,))
        fc2   = Layer(f"fc2{suf}", "fc", (512,), (128,))
        fc3   = Layer(f"fc3{suf}", "fc", (128,), (128,))
        fc4   = Layer(f"fc4{suf}", "fc", (128,), (128,))
        fc5   = Layer(f"fc5{suf}", "fc", (640,), (128,))

        dumpModel.add_layer(fc0,   deps)
        dumpModel.add_layer(fc1,   deps)
        dumpModel.add_layer(fc2,   deps)
        dumpModel.add_layer(fc3,   [fc0.name, fc1.name, fc2.name])
        dumpModel.add_layer(fc4,   [fc0.name, fc1.name, fc2.name])
        dumpModel.add_layer(fc5,   [fc3.name, fc4.name])

        deps = [fc5.name]

    return dumpModel, SL, num_blocks


RESNET_CONFIGS = {
    # depth: (block_type, blocks per stage)
    18:  ("basic",      [2, 2, 2, 2]),
    34:  ("basic",      [3, 4, 6, 3]),
    50:  ("bottleneck", [3, 4, 6, 3]),
    101: ("bottleneck", [3, 4, 23, 3]),
    152: ("bottleneck", [3, 8, 36, 3]),
}

# def get_model_resnet(depth=50, IMG=224, num_classes=1000):

def get_model_resnet(depth=18, IMG=224, num_classes=10, lora_rank=8, cifar=False, lora_stages=(1, 2, 3, 4),
                     lora_blocks=None):

    """
    ResNet mapped onto HARP:
      conv (+BN+ReLU)  -> "fc"        ANALOG: crossbar weights (K=k*k*C_in) x (N=C_out),
                                      analog_rows = H_out*W_out MVMs (one per output pixel)
      residual add     -> "residual"  ACIM PPUs, (C,), analog_rows = H*W
      maxpool/avgpool  -> "layernorm" digital, (H*W, C) rows owned by the layer (fixed_rows)
      classifier       -> "fc"        ANALOG, (C,) -> (num_classes,)
      LoRA (lora_rank > 0) -> on every residual-block conv (incl. proj) of the stages in lora_stages (1-4)
                              and the blocks in lora_blocks (counted from 0 over all stages; None = all),
                              never on the stem or classifier:
                              A "gemm" (M,K)->(M,r), B "gemm" (M,r)->(M,C_out) on the digital units,
                              merge "LoRAresidual" (M = H_out*W_out pixels)
    Stem:
      cifar=False (ImageNet): 7x7/2 conv + 3x3/2 maxpool  (224x224 -> 56x56 into stage 1)
      cifar=True  (CIFAR)   : 3x3/1 conv, no maxpool      (32x32  -> 32x32 into stage 1)
    SL is returned as 1; per-layer analog_rows scales analog latency instead.
    """
    if depth not in RESNET_CONFIGS:
        raise ValueError(f"Unsupported ResNet depth {depth}; choose from {list(RESNET_CONFIGS)}")

    block_type, stage_blocks = RESNET_CONFIGS[depth]
    expansion = 4 if block_type == "bottleneck" else 1
    resnet = Model(f"ResNet{depth}")

    def down(x, s):  # spatial size after a padded conv/pool with stride s
        return (x + s - 1) // s

    def conv_analog(name, H_in, C_in, C_out, k, s):
        """Conv k x k / stride s as an analog fc layer. Returns (layer, H_out).
        Name gets an "fc_" prefix: the scheduler identifies analog layers by name."""
        H_out = down(H_in, s)
        L = Layer(f"fc_{name}", "fc", (k * k * C_in,), (C_out,))
        L.analog_rows = H_out * H_out
        return L, H_out

    def add_conv(conv, src, use_lora=True):
        """Add an analog conv; if lora_rank > 0 attach a digital LoRA branch
        (A: K -> r, B: r -> C_out, merged with the conv output). Returns the output node name."""
        resnet.add_layer(conv, [src])
        if lora_rank <= 0 or not use_lora:
            return conv.name
        out = _add_lora(resnet, conv, src, conv.input_shape[0], conv.output_shape[0], lora_rank,
                        rows=conv.analog_rows)
        return out

    # --- Stem ---
    if cifar:
        # conv 3x3/1 (+BN+ReLU), no maxpool
        conv1, H = conv_analog("conv1", IMG, 3, 64, k=3, s=1)
        resnet.add_layer(conv1, [])
        prev_input = conv1.name
    else:
        # conv 7x7/2 (+BN+ReLU) -> maxpool 3x3/2
        conv1, H = conv_analog("conv1", IMG, 3, 64, k=7, s=2)
        H_pool   = down(H, 2)
        maxpool  = Layer("maxpool", "layernorm", (H * H, 64), (H_pool * H_pool, 64))
        maxpool.fixed_rows = True

        resnet.add_layer(conv1,   [])
        resnet.add_layer(maxpool, [conv1.name])
        prev_input = maxpool.name
        H = H_pool

    C_in = 64
    num_blocks = 0

    # --- Residual Stages ---
    stage_channels = [64, 128, 256, 512]
    stage_strides  = [1, 2, 2, 2]

    for s, (n_blocks, C, stride0) in enumerate(zip(stage_blocks, stage_channels, stage_strides)):
        for b in range(n_blocks):
            use_lora = (s + 1) in lora_stages and (lora_blocks is None or num_blocks in lora_blocks)
            suf    = f"_b{num_blocks}"   # global block index: scheduler groups nodes by _b<N>
            stride = stride0 if b == 0 else 1
            C_out  = C * expansion

            # define all layers in this block (BN/ReLU folded into each conv)
            if block_type == "basic":
                # 3x3 (stride) -> 3x3
                conv_a, H_out = conv_analog(f"conv_a{suf}", H,     C_in, C, k=3, s=stride)
                conv_b, _     = conv_analog(f"conv_b{suf}", H_out, C,    C, k=3, s=1)
                convs = [conv_a, conv_b]
            else:
                # 1x1 -> 3x3 (stride) -> 1x1 (expand x4)
                conv_a, _     = conv_analog(f"conv_a{suf}", H,     C_in, C,     k=1, s=1)
                conv_b, H_out = conv_analog(f"conv_b{suf}", H,     C,    C,     k=3, s=stride)
                conv_c, _     = conv_analog(f"conv_c{suf}", H_out, C,    C_out, k=1, s=1)
                convs = [conv_a, conv_b, conv_c]

            # projection shortcut when shape changes (1x1 conv, stride)
            needs_proj = (stride != 1) or (C_in != C_out)
            proj = conv_analog(f"proj{suf}", H, C_in, C_out, k=1, s=stride)[0] if needs_proj else None

            res = Layer(f"residual{suf}", "residual", (C_out,), (C_out,))
            res.analog_rows = H_out * H_out

            # add to graph: chain convs from prev_input (each with an optional LoRA branch)
            x = prev_input
            for conv in convs:
                x = add_conv(conv, x, use_lora)
            shortcut = add_conv(proj, prev_input, use_lora) if proj else prev_input
            resnet.add_layer(res, [x, shortcut])

            # prepare for next block
            prev_input = res.name
            H, C_in = H_out, C_out
            num_blocks += 1

    # --- Head ---
    avgpool = Layer("avgpool", "layernorm", (H * H, C_in), (1, C_in))
    avgpool.fixed_rows = True
    fc      = Layer("fc",      "fc",        (C_in,),       (num_classes,))

    resnet.add_layer(avgpool, [prev_input])
    resnet.add_layer(fc,      [avgpool.name])

    return resnet, 1, num_blocks

# ============================================================
# CCT: Compact Convolutional Transformer (Hassani et al., 2021)
# ============================================================
# variant: (num_layers, num_heads, mlp_ratio, embedding_dim)
CCT_CONFIGS = {
    2:  (2,  2, 1, 128),
    4:  (4,  2, 1, 128),
    6:  (6,  4, 2, 256),
    7:  (7,  4, 2, 256),
    14: (14, 6, 3, 384),
}


def _to_digital(model, SL):
    """Move all analog layers of `model` to the digital units (no ACIM):
      fc       -> "dfc..."       gemm (rows, d_in) x (d_in, d_out) with static FP16 weights kept in SRAM
      residual -> "dresidual..." element-wise sum on a PMCA instead of in the ACIM tiles' PPUs
    The new names keep these nodes away from the scheduler rules for names starting with fc/residual."""
    names = {}
    for node, data in model.graph.nodes(data=True):
        L = data["layer"]
        if L.type not in ("fc", "residual"):
            continue
        rows = round(SL * getattr(L, "analog_rows", 1))      # tokens; pixels for convs; 1 for the classifier
        L.static_weights = L.type == "fc"
        L.type = "gemm" if L.type == "fc" else "LoRAresidual"
        L.input_shape, L.output_shape = (rows, L.input_shape[0]), (rows, L.output_shape[0])
        L.name = names[node] = "d" + node
    model.graph = nx.relabel_nodes(model.graph, names)


def get_model_cct(variant=7, IMG=32, num_classes=10, kernel=3, n_conv=1, lora_rank=8, lora_blocks=None, lora_chunk=False,
                  digital_only=False):
    """
    CCT-<variant>/<kernel>x<n_conv> mapped onto HARP.
      Conv tokenizer (n_conv x [conv k x k (+ReLU) -> maxpool 3x3/2]):
        conv     -> "fc"        ANALOG, weights (k*k*C_in) x C_out; analog_rows = pixels / SL so the
                                chunked scheduler runs pixels MVMs in total
        maxpool  -> "layernorm" digital, (pixels, C), fixed_rows (one node, not chunked)
      Transformer encoder (pre-norm, as in the CCT code), per block b:
        layernorm0 -> fc1/fc2/fc3 (Q,K,V) -> atten -> fc4 (proj) -> residual1 (+ block input)
        -> layernorm1 -> fc5 -> gelu -> fc6 -> residual2 (+ layernorm1 output)
      Sequence pooling + head:
        layernorm_final -> fc_attpool (dim -> 1 per token, analog) -> softmax_pool over tokens (digital)
        -> seqpool gemm (1 x SL) x (SL x dim) (digital) -> fc classifier (analog, 1 MVM)
      LoRA (lora_rank > 0): on Q, K, V and the attention projection of the blocks in lora_blocks
        (default: all blocks). A/B are digital gemms (SL, d_in)->(SL, r)->(SL, d_out) merged by a
        "LoRAresidual", like ResNet. Tokenizer, MLP and head get no LoRA.
      digital_only: no analog layers; see _to_digital.
      Positional embedding and dropout are omitted (negligible cost).
    Returns (model, SL, num_blocks) with SL = number of tokens after the tokenizer.
    """
    if variant not in CCT_CONFIGS:
        raise ValueError(f"Unsupported CCT variant {variant}; choose from {list(CCT_CONFIGS)}")
    num_layers, num_heads, mlp_ratio, dim = CCT_CONFIGS[variant]
    head_dim = dim // num_heads
    hidden = dim * mlp_ratio
    lora_blocks = set(range(num_layers)) if lora_blocks is None else set(lora_blocks)

    model = Model(f"CCT{variant}_{kernel}x{n_conv}")

    # --- tokenizer geometry (CCT: stride = max(1, k//2 - 1), padding = max(1, k//2)) ---
    stride, pad = max(1, kernel // 2 - 1), max(1, kernel // 2)
    conv_out = lambda h: (h + 2 * pad - kernel) // stride + 1
    pool_out = lambda h: (h + 2 * 1 - 3) // 2 + 1
    chans = [3] + [64] * (n_conv - 1) + [dim]
    sizes, H = [], IMG
    for i in range(n_conv):
        Hc = conv_out(H); Hp = pool_out(Hc)
        sizes.append((H, Hc, Hp)); H = Hp
    SL = H * H                                   # tokens

    # --- Conv tokenizer ---
    prev = None
    for i, (H_in, Hc, Hp) in enumerate(sizes):
        conv = Layer(f"fc_tok_conv{i}", "fc", (kernel * kernel * chans[i],), (chans[i + 1],))
        conv.analog_rows = (Hc * Hc) / SL        # scheduler multiplies by chunk size (sum over chunks = SL)
        pool = Layer(f"tok_pool{i}", "layernorm", (Hc * Hc, chans[i + 1]), (Hp * Hp, chans[i + 1]))
        pool.fixed_rows = True
        model.add_layer(conv, [prev] if prev else [])
        model.add_layer(pool, [conv.name])
        prev = pool.name

    def lora(base, src, d_in, d_out, use):
        """Add `base` (analog fc); optionally attach a digital-GEMM LoRA branch. Returns output name."""
        model.add_layer(base, [src])
        if lora_rank <= 0 or not use:
            return base.name
        out = _add_lora(model, base, src, d_in, d_out, lora_rank, rows=SL, chunk=lora_chunk)
        return out

    # --- Transformer encoder ---
    for b in range(num_layers):
        suf = f"_b{b}"
        use = b in lora_blocks
        ln0   = Layer(f"layernorm0{suf}", "layernorm", (SL, dim), (SL, dim))
        fc1   = Layer(f"fc1{suf}", "fc", (dim,), (dim,))      # Q
        fc2   = Layer(f"fc2{suf}", "fc", (dim,), (dim,))      # K
        fc3   = Layer(f"fc3{suf}", "fc", (dim,), (dim,))      # V
        atten = Layer(f"atten{suf}", "atten", (SL, head_dim), (SL, head_dim * num_heads))
        fc4   = Layer(f"fc4{suf}", "fc", (dim,), (dim,))      # attention projection
        res1  = Layer(f"residual1{suf}", "residual", (dim,), (dim,))
        ln1   = Layer(f"layernorm1{suf}", "layernorm", (SL, dim), (SL, dim))
        fc5   = Layer(f"fc5{suf}", "fc", (dim,), (hidden,))
        gelu  = Layer(f"gelu{suf}", "gelu", (SL, hidden), (SL, hidden))
        fc6   = Layer(f"fc6{suf}", "fc", (hidden,), (dim,))
        res2  = Layer(f"residual2{suf}", "residual", (dim,), (dim,))

        model.add_layer(ln0, [prev])
        q = lora(fc1, ln0.name, dim, dim, use)
        k = lora(fc2, ln0.name, dim, dim, use)
        v = lora(fc3, ln0.name, dim, dim, use)
        model.add_layer(atten, [q, k, v])
        o = lora(fc4, atten.name, dim, dim, use)
        model.add_layer(res1, [o, prev])
        model.add_layer(ln1,  [res1.name])
        model.add_layer(fc5,  [ln1.name])
        model.add_layer(gelu, [fc5.name])
        model.add_layer(fc6,  [gelu.name])
        model.add_layer(res2, [fc6.name, ln1.name])
        prev = res2.name

    # --- Sequence pooling + classifier ---
    ln_f    = Layer("layernorm_final", "layernorm", (SL, dim), (SL, dim))
    attpool = Layer("fc_attpool", "fc", (dim,), (1,))
    smax    = Layer("softmax_pool", "softmax", (1, SL), (1, SL))
    seqpool = Layer("seqpool", "gemm", (1, SL), (1, dim))
    seqpool.fixed_rows = True
    fc      = Layer("fc", "fc", (dim,), (num_classes,))
    fc.analog_rows = 1 / SL                      # one pooled vector, not SL tokens

    model.add_layer(ln_f,    [prev])
    model.add_layer(attpool, [ln_f.name])
    model.add_layer(smax,    [attpool.name])
    model.add_layer(seqpool, [smax.name, ln_f.name])
    model.add_layer(fc,      [seqpool.name])

    if digital_only:
        _to_digital(model, SL)
    return model, SL, num_layers

def get_model_mobileBERT(num_blocks=24, SL=128):
    mobileBERT = Model("MobileBERT")
    prev_fc15  = None

    # --- Embedding Layers ---
    # token, position, segment embeddings, followed by linear transform and dropout
    emb_word = Layer("emb_word", "embedding", (SL,), (128,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (512,))
    emb_seg  = Layer("emb_seg",  "embedding", (SL,), (512,))
    emb_lin  = Layer("emb_lin",  "fc",        (384,), (512,))   # transforms concat(word,pos,seg)

    # assemble embedding dependencies
    mobileBERT.add_layer(emb_word, [])
    mobileBERT.add_layer(emb_pos,  [])
    mobileBERT.add_layer(emb_seg,  [])
    mobileBERT.add_layer(emb_lin,  [emb_word.name, emb_pos.name, emb_seg.name])
 
    # the first block will depend on the embedding output
    prev_input = emb_lin.name

    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        # define all layers in block b
        fc1   = Layer(f"fc1{suf}",   "fc",       (512,), (128,))
        fc2   = Layer(f"fc2{suf}",   "fc",       (512,), (128,))
        fc3   = Layer(f"fc3{suf}",   "fc",       (128,), (128,))
        fc4   = Layer(f"fc4{suf}",   "fc",       (128,), (128,))
        fc5   = Layer(f"fc5{suf}",   "fc",       (512,), (128,))
        atten = Layer(f"atten{suf}","atten",    (SL,32), (SL,32*4))
        fc6   = Layer(f"fc6{suf}",   "fc",       (128,), (128,))
        res1  = Layer(f"residual1{suf}","residual",(128,), (128,))
        fc7   = Layer(f"fc7{suf}",   "fc",       (128,), (512,))
        fc8   = Layer(f"fc8{suf}",   "fc",       (512,), (128,))
        res2  = Layer(f"residual2{suf}","residual",(128,), (128,))
        fc9   = Layer(f"fc9{suf}",   "fc",       (128,), (512,))
        fc10  = Layer(f"fc10{suf}",  "fc",       (512,), (128,))
        res3  = Layer(f"residual3{suf}","residual",(128,), (128,))
        fc11  = Layer(f"fc11{suf}",  "fc",       (128,), (512,))
        fc12  = Layer(f"fc12{suf}",  "fc",       (512,), (128,))
        res4  = Layer(f"residual4{suf}","residual",(128,), (128,))
        fc13  = Layer(f"fc13{suf}",  "fc",       (128,), (512,))
        fc14  = Layer(f"fc14{suf}",  "fc",       (512,), (128,))
        res5  = Layer(f"residual5{suf}","residual",(128,), (128,))
        fc15  = Layer(f"fc15{suf}",  "fc",       (128,), (512,))

        # build dependency lists chaining from prev_input
        deps_fc1   = [prev_input]
        deps_fc2   = deps_fc1.copy()
        deps_fc3   = [fc2.name] 
        deps_fc4   = [fc2.name]
        deps_fc5   = deps_fc1.copy()
        deps_atten = [fc3.name, fc4.name, fc5.name]
        deps_fc6   = [atten.name]
        deps_res1  = [fc1.name, fc6.name]
        deps_fc7   = [res1.name]
        deps_fc8   = [fc7.name]
        deps_res2  = [res1.name, fc8.name]
        deps_fc9   = [res2.name]
        deps_fc10  = [fc9.name]
        deps_res3  = [res2.name, fc10.name]
        deps_fc11  = [res3.name]
        deps_fc12  = [fc11.name]
        deps_res4  = [res3.name, fc12.name]
        deps_fc13  = [res4.name]
        deps_fc14  = [fc13.name]
        deps_res5  = [res4.name, fc14.name]
        deps_fc15  = [res5.name]

        # add to graph
        mobileBERT.add_layer(fc1,   deps_fc1)
        mobileBERT.add_layer(fc2,   deps_fc2)
        mobileBERT.add_layer(fc3,   deps_fc3)
        mobileBERT.add_layer(fc4,   deps_fc4)
        mobileBERT.add_layer(fc5,   deps_fc5)
        mobileBERT.add_layer(atten, deps_atten)
        mobileBERT.add_layer(fc6,   deps_fc6)
        mobileBERT.add_layer(res1,  deps_res1)
        mobileBERT.add_layer(fc7,   deps_fc7)
        mobileBERT.add_layer(fc8,   deps_fc8)
        mobileBERT.add_layer(res2,  deps_res2)
        mobileBERT.add_layer(fc9,   deps_fc9)
        mobileBERT.add_layer(fc10,  deps_fc10)
        mobileBERT.add_layer(res3,  deps_res3)
        mobileBERT.add_layer(fc11,  deps_fc11)
        mobileBERT.add_layer(fc12,  deps_fc12)
        mobileBERT.add_layer(res4,  deps_res4)
        mobileBERT.add_layer(fc13,  deps_fc13)
        mobileBERT.add_layer(fc14,  deps_fc14)
        mobileBERT.add_layer(res5,  deps_res5)
        mobileBERT.add_layer(fc15,  deps_fc15)

        # prepare for next block
        prev_input = fc15.name

    return mobileBERT, SL, num_blocks

def _add_lora(model, base, src, d_in, d_out, r, rows, chunk=False):
    """Attach a digital LoRA branch in parallel with `base`; returns the merged output's name.
      A: (rows, d_in) -> (rows, r)   B: (rows, r) -> (rows, d_out)   merge: base(x) + B(A(x))
    rows = SL for transformers, H*W for convs.
    chunk=True pipelines the branch in SL chunks like its base layer (only valid when rows == SL);
    otherwise A, B and the merge each run as one node over all rows."""
    A     = Layer(f"{base.name}_loraA", "gemm",         (rows, d_in),  (rows, r))
    B     = Layer(f"{base.name}_loraB", "gemm",         (rows, r),     (rows, d_out))
    merge = Layer(f"{base.name}_lora",  "LoRAresidual", (rows, d_out), (rows, d_out))
    for L, role in ((A, "A"), (B, "B"), (merge, "merge")):
        L.lora = True
        L.lora_role = role                                # used by --lora_cost calibrated_* (nodes/cost_models.py)
        L.analog_rows = getattr(base, "analog_rows", 1)   # rows per SL step (pixels for convs), scales link transfers
        L.fixed_rows = not chunk
    model.add_layer(A,     [src])
    model.add_layer(B,     [A.name])
    model.add_layer(merge, [base.name, B.name])
    return merge.name


def get_model_mobileBERT_LORA(num_blocks=24, SL=128, lora_rank=8, lora_blocks=None, lora_chunk=False):
    """MobileBERT with LoRA on Q, K, V and the attention output projection of the blocks in
    lora_blocks (0-based; None = all)."""
    if lora_rank < 1:
        raise ValueError("lora_rank must be at least 1; use get_model_mobileBERT for the no-LoRA baseline")
    mobileBERT = Model("MobileBERTLoRA")
    lora_blocks = set(range(num_blocks)) if lora_blocks is None else set(lora_blocks)
    # num_blocks = 2

    def add_fc(base, src, d_in, d_out, use):
        """Add `base` (analog fc), with a LoRA branch if `use`. Returns the output node name."""
        mobileBERT.add_layer(base, [src])
        if not use:
            return base.name
        return _add_lora(mobileBERT, base, src, d_in, d_out, lora_rank, rows=SL, chunk=lora_chunk)

    # --- Embedding Layers ---
    emb_word = Layer("emb_word", "embedding", (SL,), (128,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (512,))
    emb_seg  = Layer("emb_seg",  "embedding", (SL,), (512,))
    emb_lin  = Layer("emb_lin",  "fc",        (384,), (512,))

    mobileBERT.add_layer(emb_word, [])
    mobileBERT.add_layer(emb_pos,  [])
    mobileBERT.add_layer(emb_seg,  [])
    mobileBERT.add_layer(emb_lin,  [emb_word.name, emb_pos.name, emb_seg.name])
    mobileBERT.add_layer(emb_lin,  [])


    prev_input = emb_lin.name

    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        fc1   = Layer(f"fc1{suf}",   "fc",       (512,), (128,))
        fc2   = Layer(f"fc2{suf}",   "fc",       (512,), (128,))
        fc3   = Layer(f"fc3{suf}",   "fc",       (128,), (128,))   # Q
        fc4   = Layer(f"fc4{suf}",   "fc",       (128,), (128,))   # K
        fc5   = Layer(f"fc5{suf}",   "fc",       (512,), (128,))   # V
        atten = Layer(f"atten{suf}", "atten",    (SL,32), (SL,32*4))
        fc6   = Layer(f"fc6{suf}",   "fc",       (128,), (128,))   # output proj
        res1  = Layer(f"residual1{suf}","residual",(128,), (128,))
        fc7   = Layer(f"fc7{suf}",   "fc",       (128,), (512,))
        fc8   = Layer(f"fc8{suf}",   "fc",       (512,), (128,))
        res2  = Layer(f"residual2{suf}","residual",(128,), (128,))
        fc9   = Layer(f"fc9{suf}",   "fc",       (128,), (512,))
        fc10  = Layer(f"fc10{suf}",  "fc",       (512,), (128,))
        res3  = Layer(f"residual3{suf}","residual",(128,), (128,))
        fc11  = Layer(f"fc11{suf}",  "fc",       (128,), (512,))
        fc12  = Layer(f"fc12{suf}",  "fc",       (512,), (128,))
        res4  = Layer(f"residual4{suf}","residual",(128,), (128,))
        fc13  = Layer(f"fc13{suf}",  "fc",       (128,), (512,))
        fc14  = Layer(f"fc14{suf}",  "fc",       (512,), (128,))
        res5  = Layer(f"residual5{suf}","residual",(128,), (128,))
        fc15  = Layer(f"fc15{suf}",  "fc",       (128,), (512,))

        # bottlenecks
        mobileBERT.add_layer(fc1, [prev_input])
        mobileBERT.add_layer(fc2, [prev_input])

        # Q, K, V + LoRA
        use = b in lora_blocks
        q = add_fc(fc3, fc2.name,   128, 128, use)
        k = add_fc(fc4, fc2.name,   128, 128, use)
        v = add_fc(fc5, prev_input, 512, 128, use)

        # attention on LoRA-adapted Q, K, V
        mobileBERT.add_layer(atten, [q, k, v])
        # mobileBERT.add_layer(atten, [fc3.name, fc4.name, fc5.name])

        # output projection + LoRA
        o = add_fc(fc6, atten.name, 128, 128, use)

        mobileBERT.add_layer(res1, [fc1.name, o])
        # mobileBERT.add_layer(res1, [fc1.name, fc6.name])

        # FFN stack (unchanged)
        mobileBERT.add_layer(fc7,  [res1.name])
        mobileBERT.add_layer(fc8,  [fc7.name])
        mobileBERT.add_layer(res2, [res1.name, fc8.name])
        mobileBERT.add_layer(fc9,  [res2.name])
        mobileBERT.add_layer(fc10, [fc9.name])
        mobileBERT.add_layer(res3, [res2.name, fc10.name])
        mobileBERT.add_layer(fc11, [res3.name])
        mobileBERT.add_layer(fc12, [fc11.name])
        mobileBERT.add_layer(res4, [res3.name, fc12.name])
        mobileBERT.add_layer(fc13, [res4.name])
        mobileBERT.add_layer(fc14, [fc13.name])
        mobileBERT.add_layer(res5, [res4.name, fc14.name])
        mobileBERT.add_layer(fc15, [res5.name])

        prev_input = fc15.name

    return mobileBERT, SL, num_blocks

def get_model_BERT_B(num_blocks=12, SL=128):
    BERT_B = Model("BERT_B")

    # --- Embedding Layers ---
    # token, position, segment embeddings, followed by linear transform and dropout
    emb_word = Layer("emb_word", "embedding", (SL,), (768,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (768,))
    emb_seg  = Layer("emb_seg",  "embedding", (SL,), (768,))
    #emb_lin  = Layer("emb_lin",  "fc",        (384,), (512,))   # transforms concat(word,pos,seg)
    emb_layernorm   = Layer(f"layernorm0",  "layernorm", (SL,768), (SL,768))

    # assemble embedding dependencies
    BERT_B.add_layer(emb_word, [])
    BERT_B.add_layer(emb_pos,  [])
    BERT_B.add_layer(emb_seg,  [])
    BERT_B.add_layer(emb_layernorm,  [emb_word.name, emb_pos.name, emb_seg.name])
 
    # the first block will depend on the embedding output
    prev_input = emb_layernorm.name

    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        # define all layers in block b
        fc1   = Layer(f"fc1{suf}",   "fc",       (768,), (768,))
        fc2   = Layer(f"fc2{suf}",   "fc",       (768,), (768,))
        fc3   = Layer(f"fc3{suf}",   "fc",       (768,), (768,))
        atten = Layer(f"atten{suf}","atten",    (SL,64), (SL,64*12))
        fc4   = Layer(f"fc4{suf}",   "fc",       (768,), (768,))
        res1  = Layer(f"residual1{suf}","residual",(768,), (768,))
        layernorm1   = Layer(f"layernorm1{suf}",  "layernorm", (SL,768), (SL,768))
        fc5   = Layer(f"fc5{suf}",   "fc",       (768,), (3072,))
        gelu   = Layer(f"gelu{suf}",  "gelu", (SL,3072), (SL,3072))
        fc6   = Layer(f"fc6{suf}",   "fc",       (3072,), (768,))
        res2  = Layer(f"residual2{suf}","residual",(768,), (768,))
        layernorm2   = Layer(f"layernorm2{suf}",  "layernorm", (SL,768), (SL,768))

        # build dependency lists chaining from prev_input
        deps_fc1   = [prev_input]
        deps_fc2   = deps_fc1.copy()
        deps_fc3   = deps_fc1.copy()
        deps_atten = [fc1.name, fc2.name, fc3.name]
        deps_fc4   = [atten.name]
        deps_res1  = [fc4.name, prev_input]
        deps_layernorm1   = [res1.name]
        deps_fc5   = [layernorm1.name]
        deps_gelu   = [fc5.name]
        deps_fc6   = [gelu.name]
        deps_res2  = [fc6.name, layernorm1.name]
        deps_layernorm2   = [res2.name]

        # add to graph
        BERT_B.add_layer(fc1,   deps_fc1)
        BERT_B.add_layer(fc2,   deps_fc2)
        BERT_B.add_layer(fc3,   deps_fc3)
        BERT_B.add_layer(atten, deps_atten)
        BERT_B.add_layer(fc4,   deps_fc4)
        BERT_B.add_layer(res1,  deps_res1)
        BERT_B.add_layer(layernorm1,   deps_layernorm1)
        BERT_B.add_layer(fc5,   deps_fc5)
        BERT_B.add_layer(gelu,   deps_gelu)
        BERT_B.add_layer(fc6,   deps_fc6)
        BERT_B.add_layer(res2,  deps_res2)
        BERT_B.add_layer(layernorm2,   deps_layernorm2)

        # prepare for next block
        prev_input = layernorm2.name

    return BERT_B, SL, num_blocks

def get_model_ALBERT_B(num_blocks=12, SL=128):
    ALBERT_B = Model("ALBERT_B")

    # --- Embedding Layers ---
    # token, position, segment embeddings, followed by linear transform and dropout
    emb_word = Layer("emb_word", "embedding", (SL,), (768,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (768,))
    emb_seg  = Layer("emb_seg",  "embedding", (SL,), (768,))
    #emb_lin  = Layer("emb_lin",  "fc",        (384,), (512,))   # transforms concat(word,pos,seg)
    emb_layernorm   = Layer(f"layernorm0",  "layernorm", (SL,768), (SL,768))

    # assemble embedding dependencies
    ALBERT_B.add_layer(emb_word, [])
    ALBERT_B.add_layer(emb_pos,  [])
    ALBERT_B.add_layer(emb_seg,  [])
    ALBERT_B.add_layer(emb_layernorm,  [emb_word.name, emb_pos.name, emb_seg.name])
 
    # the first block will depend on the embedding output
    prev_input = emb_layernorm.name

    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        # define all layers in block b
        fc1   = Layer(f"fc1{suf}",   "fc",       (768,), (768,))
        # fc1   = Layer(f"gemm1{suf}",   "gemm",       (SL,768), (SL,768))
        fc2   = Layer(f"fc2{suf}",   "fc",       (768,), (768,))
        # fc2   = Layer(f"gemm2{suf}",   "gemm",       (SL,768), (SL,768))
        fc3   = Layer(f"fc3{suf}",   "fc",       (768,), (768,))
        # fc3   = Layer(f"gemm3{suf}",   "gemm",       (SL,768), (SL,768))
        atten = Layer(f"atten{suf}","atten",    (SL,64), (SL,64*12))
        fc4   = Layer(f"fc4{suf}",   "fc",       (768,), (768,))
        # fc4   = Layer(f"gemm4{suf}",   "gemm",       (SL,768), (SL,768))
        res1  = Layer(f"residual1{suf}","residual",(768,), (768,))
        layernorm1   = Layer(f"layernorm1{suf}",  "layernorm", (SL,768), (SL,768))
        # fc5   = Layer(f"fc5{suf}",   "fc",       (768,), (3072,))
        fc5   = Layer(f"gemm1{suf}",   "gemm",       (SL,768), (SL,3072))
        gelu   = Layer(f"gelu{suf}",  "gelu", (SL,3072), (SL,3072))
        # fc6   = Layer(f"fc6{suf}",   "fc",       (3072,), (768,))
        fc6   = Layer(f"gemm2{suf}",   "gemm",       (SL,3072), (SL,768))
        res2  = Layer(f"residual2{suf}","residual",(768,), (768,))
        layernorm2   = Layer(f"layernorm2{suf}",  "layernorm", (SL,768), (SL,768))

        # build dependency lists chaining from prev_input
        deps_fc1   = [prev_input]
        deps_fc2   = deps_fc1.copy()
        deps_fc3   = deps_fc1.copy()
        deps_atten = [fc1.name, fc2.name, fc3.name]
        deps_fc4   = [atten.name]
        deps_res1  = [fc4.name, prev_input]
        deps_layernorm1   = [res1.name]
        deps_fc5   = [layernorm1.name]
        deps_gelu   = [fc5.name]
        deps_fc6   = [gelu.name]
        deps_res2  = [fc6.name, layernorm1.name]
        deps_layernorm2   = [res2.name]

        # add to graph
        ALBERT_B.add_layer(fc1,   deps_fc1)
        ALBERT_B.add_layer(fc2,   deps_fc2)
        ALBERT_B.add_layer(fc3,   deps_fc3)
        ALBERT_B.add_layer(atten, deps_atten)
        ALBERT_B.add_layer(fc4,   deps_fc4)
        ALBERT_B.add_layer(res1,  deps_res1)
        ALBERT_B.add_layer(layernorm1,   deps_layernorm1)
        ALBERT_B.add_layer(fc5,   deps_fc5)
        ALBERT_B.add_layer(gelu,   deps_gelu)
        ALBERT_B.add_layer(fc6,   deps_fc6)
        ALBERT_B.add_layer(res2,  deps_res2)
        ALBERT_B.add_layer(layernorm2,   deps_layernorm2)

        # prepare for next block
        prev_input = layernorm2.name

    return ALBERT_B, SL, num_blocks


def get_model_BERT_L(num_blocks=24, SL=128):
    BERT_L = Model("BERT_L")

    # --- Embedding Layers ---
    # token, position, segment embeddings, followed by linear transform and dropout
    emb_word = Layer("emb_word", "embedding", (SL,), (1024,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (1024,))
    emb_seg  = Layer("emb_seg",  "embedding", (SL,), (1024,))
    #emb_lin  = Layer("emb_lin",  "fc",        (384,), (512,))   # transforms concat(word,pos,seg)
    emb_layernorm   = Layer(f"layernorm0",  "layernorm", (SL,1024), (SL,1024))

    # assemble embedding dependencies
    BERT_L.add_layer(emb_word, [])
    BERT_L.add_layer(emb_pos,  [])
    BERT_L.add_layer(emb_seg,  [])
    BERT_L.add_layer(emb_layernorm,  [emb_word.name, emb_pos.name, emb_seg.name])
 
    # the first block will depend on the embedding output
    prev_input = emb_layernorm.name

    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        # define all layers in block b
        fc1   = Layer(f"fc1{suf}",   "fc",       (1024,), (1024,))
        fc2   = Layer(f"fc2{suf}",   "fc",       (1024,), (1024,))
        fc3   = Layer(f"fc3{suf}",   "fc",       (1024,), (1024,))
        atten = Layer(f"atten{suf}","atten",    (SL,64), (SL,64*16))
        fc4   = Layer(f"fc4{suf}",   "fc",       (1024,), (1024,))
        res1  = Layer(f"residual1{suf}","residual",(1024,), (1024,))
        layernorm1   = Layer(f"layernorm1{suf}",  "layernorm", (SL,1024), (SL,1024))
        fc5   = Layer(f"fc5{suf}",   "fc",       (1024,), (4096,))
        gelu   = Layer(f"gelu{suf}",  "gelu", (SL,4096), (SL,4096))
        fc6   = Layer(f"fc6{suf}",   "fc",       (4096,), (1024,))
        res2  = Layer(f"residual2{suf}","residual",(1024,), (1024,))
        layernorm2   = Layer(f"layernorm2{suf}",  "layernorm", (SL,1024), (SL,1024))

        # build dependency lists chaining from prev_input
        deps_fc1   = [prev_input]
        deps_fc2   = deps_fc1.copy()
        deps_fc3   = deps_fc1.copy()
        deps_atten = [fc1.name, fc2.name, fc3.name]
        deps_fc4   = [atten.name]
        deps_res1  = [fc4.name, prev_input]
        deps_layernorm1   = [res1.name]
        deps_fc5   = [layernorm1.name]
        deps_gelu   = [fc5.name]
        deps_fc6   = [gelu.name]
        deps_res2  = [fc6.name, layernorm1.name]
        deps_layernorm2   = [res2.name]

        # add to graph
        BERT_L.add_layer(fc1,   deps_fc1)
        BERT_L.add_layer(fc2,   deps_fc2)
        BERT_L.add_layer(fc3,   deps_fc3)
        BERT_L.add_layer(atten, deps_atten)
        BERT_L.add_layer(fc4,   deps_fc4)
        BERT_L.add_layer(res1,  deps_res1)
        BERT_L.add_layer(layernorm1,   deps_layernorm1)
        BERT_L.add_layer(fc5,   deps_fc5)
        BERT_L.add_layer(gelu,   deps_gelu)
        BERT_L.add_layer(fc6,   deps_fc6)
        BERT_L.add_layer(res2,  deps_res2)
        BERT_L.add_layer(layernorm2,   deps_layernorm2)

        # prepare for next block
        prev_input = layernorm2.name

    return BERT_L, SL, num_blocks



def get_model_NanoGPT(num_blocks=12, SL=512):
    NanoGPT = Model("NanoGPT")

    # --- Embedding Layers ---
    # token, position, segment embeddings, followed by linear transform and dropout
    emb_word = Layer("emb_word", "embedding", (SL,), (768,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (768,))
    elemwise_sum = Layer(f"residual0","residual",(768,), (768,))
    
    # assemble embedding dependencies
    NanoGPT.add_layer(emb_word, [])
    NanoGPT.add_layer(emb_pos,  [])
    NanoGPT.add_layer(elemwise_sum,  [emb_word.name, emb_pos.name])
 
    # the first block will depend on the embedding output
    prev_input = elemwise_sum.name
    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        # define all layers in block b
        layernorm1   = Layer(f"layernorm1{suf}",  "layernorm", (SL,768), (SL,768))
        fc1   = Layer(f"fc1{suf}",   "fc",       (768,), (2304,))
        atten = Layer(f"atten{suf}","atten",    (SL,64), (SL,64*12))
        fc2   = Layer(f"fc2{suf}",   "fc",       (768,), (768,))
        res1  = Layer(f"residual1{suf}","residual",(768,), (768,))
        layernorm2   = Layer(f"layernorm2{suf}",  "layernorm", (SL,768), (SL,768))
        fc3   = Layer(f"fc3{suf}",   "fc",       (768,), (3072,))
        gelu   = Layer(f"gelu{suf}",  "gelu", (SL,3072), (SL,3072))
        fc4   = Layer(f"fc4{suf}",   "fc",       (3072,), (768,))
        res2  = Layer(f"residual2{suf}","residual",(768,), (768,))        
        # layernorm3   = Layer(f"layernorm3{suf}",  "layernorm", (SL,768), (SL,768))

        # build dependency lists chaining from prev_input
        deps_layernorm1   = [prev_input]
        deps_fc1   = [layernorm1.name]
        deps_atten = [fc1.name]
        deps_fc2   = [atten.name]
        deps_res1  = [fc2.name, prev_input]
        deps_layernorm2   = [res1.name]
        deps_fc3   = [layernorm2.name]
        deps_gelu   = [fc3.name]
        deps_fc4   = [gelu.name]
        deps_res2  = [fc4.name, res1.name]
        # deps_layernorm3   = [res2.name]

        # add to graph
        NanoGPT.add_layer(layernorm1,   deps_layernorm1)
        NanoGPT.add_layer(fc1,   deps_fc1)
        NanoGPT.add_layer(atten, deps_atten)
        NanoGPT.add_layer(fc2,   deps_fc2)
        NanoGPT.add_layer(res1,  deps_res1)
        NanoGPT.add_layer(layernorm2,   deps_layernorm2)
        NanoGPT.add_layer(fc3,   deps_fc3)
        NanoGPT.add_layer(gelu,   deps_gelu)
        NanoGPT.add_layer(fc4,   deps_fc4)
        NanoGPT.add_layer(res2,  deps_res2)
        # NanoGPT.add_layer(layernorm3,   deps_layernorm3)

        # prepare for next block
        prev_input = res2.name

    # last_layer   = Layer(f"fc5_b{0}",   "fc",       (768,), (50257,))
    layernorm3   = Layer(f"layernorm3_b{0}",  "layernorm", (SL,768), (SL,768))
    last_layer   = Layer(f"fc5_b{0}",   "fc",       (768,), (50257,))
    
    deps_layernorm3   = [res2.name]
    deps_last_layer = [layernorm3.name]

    NanoGPT.add_layer(layernorm3,   deps_layernorm3)
    NanoGPT.add_layer(last_layer,   deps_last_layer)

    return NanoGPT, SL, num_blocks

def get_model_GPT2_small(num_blocks=12, SL=512):
    GPT2s = Model("NanoGPT")

    # --- Embedding Layers ---
    # token, position, segment embeddings, followed by linear transform and dropout
    emb_word = Layer("emb_word", "embedding", (SL,), (768,))
    emb_pos  = Layer("emb_pos",  "embedding", (SL,), (768,))
    elemwise_sum = Layer(f"residual0","residual",(768,), (768,))
    
    # assemble embedding dependencies
    GPT2s.add_layer(emb_word, [])
    GPT2s.add_layer(emb_pos,  [])
    GPT2s.add_layer(elemwise_sum,  [emb_word.name, emb_pos.name])
 
    # the first block will depend on the embedding output
    prev_input = elemwise_sum.name
    # --- Encoder Blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"
        # define all layers in block b
        layernorm1   = Layer(f"layernorm1{suf}",  "layernorm", (SL,768), (SL,768))
        fc1   = Layer(f"fc1{suf}",   "fc",       (768,), (2304,))
        atten = Layer(f"atten{suf}","atten",    (SL,64), (SL,64*12))
        fc2   = Layer(f"fc2{suf}",   "fc",       (768,), (768,))
        res1  = Layer(f"residual1{suf}","residual",(768,), (768,))
        layernorm2   = Layer(f"layernorm2{suf}",  "layernorm", (SL,768), (SL,768))
        fc3   = Layer(f"fc3{suf}",   "fc",       (768,), (3072,))
        gelu   = Layer(f"gelu{suf}",  "gelu", (SL,3072), (SL,3072))
        fc4   = Layer(f"fc4{suf}",   "fc",       (3072,), (768,))
        res2  = Layer(f"residual2{suf}","residual",(768,), (768,))        
        # layernorm3   = Layer(f"layernorm3{suf}",  "layernorm", (SL,768), (SL,768))

        # build dependency lists chaining from prev_input
        deps_layernorm1   = [prev_input]
        deps_fc1   = [layernorm1.name]
        deps_atten = [fc1.name]
        deps_fc2   = [atten.name]
        deps_res1  = [fc2.name, prev_input]
        deps_layernorm2   = [res1.name]
        deps_fc3   = [layernorm2.name]
        deps_gelu   = [fc3.name]
        deps_fc4   = [gelu.name]
        deps_res2  = [fc4.name, res1.name]
        # deps_layernorm3   = [res2.name]

        # add to graph
        GPT2s.add_layer(layernorm1,   deps_layernorm1)
        GPT2s.add_layer(fc1,   deps_fc1)
        GPT2s.add_layer(atten, deps_atten)
        GPT2s.add_layer(fc2,   deps_fc2)
        GPT2s.add_layer(res1,  deps_res1)
        GPT2s.add_layer(layernorm2,   deps_layernorm2)
        GPT2s.add_layer(fc3,   deps_fc3)
        GPT2s.add_layer(gelu,   deps_gelu)
        GPT2s.add_layer(fc4,   deps_fc4)
        GPT2s.add_layer(res2,  deps_res2)

        # prepare for next block
        prev_input = res2.name

    # last_layer   = Layer(f"fc5_b{0}",   "fc",       (768,), (50257,))
    layernorm3   = Layer(f"layernorm3_b{0}",  "layernorm", (SL,768), (SL,768))
    last_layer   = Layer(f"fc5_b{0}",   "fc",       (768,), (50257,))
    
    deps_layernorm3   = [res2.name]
    deps_last_layer = [layernorm3.name]

    GPT2s.add_layer(layernorm3,   deps_layernorm3)
    GPT2s.add_layer(last_layer,   deps_last_layer)


    return GPT2s, SL, num_blocks


def get_model_T5_small_encoder(num_blocks=6, SL=128, d_model=512, d_ff=2048, num_heads=8, d_kv=64):
    """
    T5-small encoder graph:
      - token embedding
      - for each block:
          layernorm -> self-attn (q,k,v,o + relpos bias) -> residual
          layernorm -> FFN (wi, wo + act) -> residual
      - final layernorm
    """
    T5_ENC = Model("T5_small_encoder")

    # --- Embedding ---
    # (Shared embedding exists in T5ForConditionalGeneration; encoder has embed_tokens too.
    # For graph purposes, keep one embedding node that produces (SL, d_model).)
    emb_tok = Layer("emb_tok", "embedding", (SL,), (d_model,))
    T5_ENC.add_layer(emb_tok, [])

    prev_input = emb_tok.name

    # --- Encoder blocks ---
    for b in range(num_blocks):
        suf = f"_b{b}"

        # Pre-norm for self-attention
        ln_sa = Layer(f"layernorm1{suf}", "layernorm", (SL, d_model), (SL, d_model))

        # Self-attention projections
        q = Layer(f"fc1{suf}", "fc", (d_model,), (d_model,))
        k = Layer(f"fc2{suf}", "fc", (d_model,), (d_model,))
        v = Layer(f"fc3{suf}", "fc", (d_model,), (d_model,))
        # Attention core (scores/softmax/weighted sum). Use your "atten" layer type.
        # Shapes here are schematic like your BERT example; adjust to your internal convention.
        attn = Layer(f"atten{suf}", "atten", (SL, d_kv), (SL, d_kv * num_heads))
        o = Layer(f"fc4{suf}", "fc", (d_model,), (d_model,))

        # Residual add after attention
        res_sa = Layer(f"residual1{suf}", "residual", (d_model,), (d_model,))

        # Pre-norm for FFN
        ln_ff = Layer(f"layernorm2{suf}", "layernorm", (SL, d_model), (SL, d_model))

        # FFN: wi: d_model -> d_ff, act, wo: d_ff -> d_model
        wi = Layer(f"fc5{suf}", "fc", (d_model,), (d_ff,)) # ReLU 
        wo = Layer(f"fc6{suf}", "fc", (d_ff,), (d_model,))

        # Residual add after FFN
        res_ff = Layer(f"residual2{suf}", "residual", (d_model, ), (d_model,))

        #ln_ff_post = Layer(f"layernorm3{suf}", "layernorm", (SL, d_model), (SL, d_model))


        # build dependency lists chaining from prev_input
        deps_ln_sa   = [prev_input]
        deps_q   = [ln_sa.name]
        deps_k   = [ln_sa.name]
        deps_v   = [ln_sa.name]
        deps_atten = [q.name, k.name, v.name]
        deps_o   = [attn.name]
        deps_res1  = [o.name, prev_input]
        deps_layernorm2   = [res_sa.name]
        deps_wi   = [ln_ff.name]
        deps_wo   = [wi.name]
        deps_res2   = [wo.name, res_sa.name]

        # --- Dependencies ---
        # LN takes prev_input
        T5_ENC.add_layer(ln_sa, deps_ln_sa)

        # q,k,v depend on ln_sa output
        T5_ENC.add_layer(q,deps_q )
        T5_ENC.add_layer(k, deps_k)
        T5_ENC.add_layer(v, deps_v)
        # attention depends on q,k,v + relpos bias table
        T5_ENC.add_layer(attn, deps_atten)
        # output projection depends on attention output
        T5_ENC.add_layer(o, deps_o)
        # residual add: (o + prev_input)
        T5_ENC.add_layer(res_sa, deps_res1)
        # FFN LN depends on residual from attention
        T5_ENC.add_layer(ln_ff,deps_layernorm2)

        # FFN path
        T5_ENC.add_layer(wi, deps_wi)
        T5_ENC.add_layer(wo, deps_wo)
        # residual add: (wo + res_sa)
        T5_ENC.add_layer(res_ff, deps_res2)

        prev_input = res_ff.name

    # Final layer norm
    ln_final = Layer(f"layernorm4_b{0}", "layernorm", (SL, d_model), (SL, d_model))
    deps_layernorm4   = [res_ff.name]
    T5_ENC.add_layer(ln_final, deps_layernorm4)

    return T5_ENC, SL, num_blocks


def get_model_T5_small_decoder(num_blocks=6, SL=1, d_model=512, d_ff=2048, num_heads=8, d_kv=64, SL_cross=128):
    """
    T5-small decoder graph:
      - token embedding (decoder input length typically differs from encoder; we reuse SL for simplicity)
      - for each block:
          layernorm -> masked self-attn -> residual
          layernorm -> cross-attn (Q from decoder, K/V from encoder) -> residual
          layernorm -> FFN -> residual
      - final layernorm
      - lm_head projection to vocab
    """
    T5_DEC = Model("T5_small_decoder")

    # Decoder embedding
    emb_tok = Layer("emb_tok", "embedding", (SL,), (d_model,))
    T5_DEC.add_layer(emb_tok, [])

    prev_input = emb_tok.name

    # IMPORTANT: decoder cross-attn needs encoder output as an input.
    # Represent this as a special "input" layer that upstream code can connect to encoder final output.
    # enc_out = Layer("enc_out", "input", (SL,), (d_model, )) #currently we can fetch from DRAM.
    # T5_DEC.add_layer(enc_out, [])
    enc_out = Layer("emb_enc_out", "embedding", (SL_cross,), (d_model, )) #currently we can fetch from DRAM.
    T5_DEC.add_layer(enc_out, [])

    for b in range(num_blocks):
        suf = f"_b{b}"

        ln_sa = Layer(f"layernorm1{suf}", "layernorm", (SL, d_model), (SL, d_model))
        # --- Masked self-attention sublayer ---
        q = Layer(f"fc1{suf}", "fc", (d_model,), (d_model,))
        k = Layer(f"fc2{suf}", "fc", (d_model,), (d_model,))
        v = Layer(f"fc3{suf}", "fc", (d_model,), (d_model,))
        attn = Layer(f"atten0{suf}", "atten", (SL, d_kv), (SL, d_kv * num_heads)) #masked self-attention, affected by prefill param
        o = Layer(f"fc4{suf}", "fc", (d_model,), (d_model,))
        res_sa = Layer(f"residual1{suf}", "residual", (SL, d_model), (SL, d_model))

        deps_ln_sa = [prev_input]
        deps_q = [ln_sa.name]
        deps_k = [ln_sa.name]
        deps_v = [ln_sa.name]
        deps_atten = [q.name, k.name, v.name] # + relpos bias table (not shown as explicit node here)
        deps_o = [attn.name]
        deps_res_sa = [o.name, prev_input]

        T5_DEC.add_layer(ln_sa, deps_ln_sa)
        T5_DEC.add_layer(q, deps_q)
        T5_DEC.add_layer(k, deps_k)
        T5_DEC.add_layer(v, deps_v)
        T5_DEC.add_layer(attn, deps_atten)
        T5_DEC.add_layer(o, deps_o)
        T5_DEC.add_layer(res_sa, deps_res_sa)

        # --- Cross-attention sublayer (EncDecAttention) ---
        ln_ca = Layer(f"layernorm2{suf}", "layernorm", (SL, d_model), (SL, d_model))
        qx = Layer(f"fc5{suf}", "fc", (d_model,), (d_model,))
        kx = Layer(f"fc6{suf}", "fc", (d_model,), (d_model,), attention_type="cross")
        vx = Layer(f"fc7{suf}", "fc", (d_model,), (d_model,), attention_type="cross")
        cross = Layer(f"atten1{suf}", "atten", (SL, d_kv), (SL, d_kv * num_heads), attention_type="cross") # cross-attention;
        ox = Layer(f"fc8{suf}", "fc", (d_model,), (d_model,))
        res_ca = Layer(f"residual2{suf}", "residual", (SL, d_model), (SL, d_model))

        deps_ln_ca = [res_sa.name]
        deps_qx = [ln_ca.name]
        deps_kx = [enc_out.name]
        deps_vx = [enc_out.name]
        deps_cross = [qx.name, kx.name, vx.name]
        deps_ox = [cross.name] 
        deps_res_ca = [ox.name, res_sa.name]

        # LN for cross-attn depends on output of self-attn residual
        T5_DEC.add_layer(ln_ca, deps_ln_ca)

        # Q comes from decoder stream (ln_ca)
        T5_DEC.add_layer(qx, deps_qx)
        # K/V come from encoder output (enc_out)
        T5_DEC.add_layer(kx, deps_kx) #enc_out
        T5_DEC.add_layer(vx, deps_vx) #enc_out

        T5_DEC.add_layer(cross, deps_cross)
        T5_DEC.add_layer(ox, deps_ox)

        # residual add: (ox + res_sa)
        T5_DEC.add_layer(res_ca, deps_res_ca)

        # --- FFN sublayer ---
        ln_ff = Layer(f"layernorm3{suf}", "layernorm", (SL, d_model), (SL, d_model))
        wi = Layer(f"fc9{suf}", "fc", (d_model,), (d_ff,)) #ReLU
        wo = Layer(f"fc10{suf}", "fc", (d_ff,), (d_model,))
        res_ff = Layer(f"residual3{suf}", "residual", (SL, d_model), (SL, d_model))

        deps_ln_ff = [res_ca.name]
        deps_wi = [ln_ff.name]
        deps_wo = [wi.name]
        deps_res_ff = [wo.name, res_ca.name]

        T5_DEC.add_layer(ln_ff, deps_ln_ff)
        T5_DEC.add_layer(wi, deps_wi)
        T5_DEC.add_layer(wo, deps_wo)
        T5_DEC.add_layer(res_ff, deps_res_ff)

        prev_input = res_ff.name

    # Final layer norm + LM head
    ln_final = Layer(f"layernorm4_b{0}", "layernorm", (SL, d_model), (SL, d_model))
    lm_head = Layer(f"fc11_b{0}", "fc", (d_model,), (32128,))  # vocab_size=32128

    T5_DEC.add_layer(ln_final, [prev_input])
    T5_DEC.add_layer(lm_head, [ln_final.name])

    return T5_DEC, SL, num_blocks, SL_cross