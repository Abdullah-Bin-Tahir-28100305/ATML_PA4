"""Task 1 compression primitives for Qwen2-family decoder models.

Contents
  * enumeration of eligible projections (q,k,v,o,gate,up,down in every block)
  * pristine-weight snapshot / restore (every condition starts from the unchanged FP16 checkpoint)
  * layer-wise calibration pipeline that collects input Gram matrices X^T X and mean |x| for every
    projection input, optionally propagating either the compressed or the dense layer outputs
  * unstructured per-output-row pruning (magnitude / Wanda), variable per-row counts, 2:4 masks
  * group-wise asymmetric uniform weight quantizer (group 128 along input columns), real bit-packing
  * AWQ-style activation-aware per-channel scaling with algebraic folding into adjacent ops
  * Gram-based layer-output error  ||W X - W_hat X||_F^2 / ||W X||_F^2  on calibration inputs

Conventions fixed across Q1/Q2/Q3 (see README):
  asymmetric b-bit quantizer per group of 128 consecutive input columns of one output row;
  scale = (max - min).clamp_min(1e-5) / (2^b - 1) stored as FP16 (quantisation uses the FP16-rounded scale);
  zero  = clamp(round(-min / scale), 0, 2^b - 1) stored as uint8;
  q     = clamp(round(w / scale) + zero, 0, 2^b - 1);   w_hat = (q - zero) * scale;
  round = torch.round (round-half-to-even);  no clipping search; no padding needed (d_in % 128 == 0);
  packing = little-endian bit-stream per output row, ceil(d_in*b/8) bytes per row (exact for our shapes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJ_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
INPUT_GROUP = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
               "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
GROUP_SIZE = 128
META_BYTES_PER_GROUP = 3  # fp16 scale (2) + uint8 zero-point (1)


def get_module(layer, name):
    return getattr(layer.self_attn, name) if name in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(layer.mlp, name)


def eligible_linears(model) -> List[Tuple[int, str, nn.Linear]]:
    out = []
    for i, layer in enumerate(model.model.layers):
        for n in PROJ_NAMES:
            out.append((i, n, get_module(layer, n)))
    return out


def unit_key(i: int, n: str) -> str:
    return f"L{i:02d}.{n}"


# ----------------------------------------------------------------------------- parameter accounting
def parameter_accounting(model) -> Dict:
    """Counts eligible / excluded parameters; shared (tied) tensors are counted once by storage pointer."""
    elig_ptrs = {m.weight.data_ptr() for _, _, m in eligible_linears(model)}
    seen = set()
    n_elig = n_other = 0
    other_detail = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if ptr in elig_ptrs:
            n_elig += p.numel()
        else:
            n_other += p.numel()
            key = name.split(".")[-2] if "layers" in name else name
            other_detail[key] = other_detail.get(key, 0) + p.numel()
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return {"n_eligible": n_elig, "n_excluded_unique": n_other, "excluded_breakdown": other_detail,
            "tied_lm_head_embedding": bool(tied), "n_eligible_tensors": len(elig_ptrs)}


# ----------------------------------------------------------------------------- snapshot / restore
class Pristine:
    """CPU copy of the unchanged checkpoint; ``restore`` reloads it before each condition."""

    def __init__(self, model):
        self.state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        self.checksum = self._checksum_model(model)

    @staticmethod
    def _checksum_model(model) -> float:
        s = 0.0
        for _, _, m in eligible_linears(model):
            s += float(m.weight.detach().float().abs().sum())
        for layer in model.model.layers:
            s += float(layer.input_layernorm.weight.float().sum()) + float(layer.post_attention_layernorm.weight.float().sum())
        return s

    @torch.no_grad()
    def restore(self, model):
        model.load_state_dict(self.state, strict=True)
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr() or not model.config.tie_word_embeddings
        cs = self._checksum_model(model)
        assert abs(cs - self.checksum) <= 1e-6 * abs(self.checksum), "restore failed"


# ----------------------------------------------------------------------------- layer-wise pipeline
@dataclass
class LayerStats:
    gram: Dict[str, torch.Tensor] = field(default_factory=dict)      # group -> (d, d) float32 X^T X
    abs_sum: Dict[str, torch.Tensor] = field(default_factory=dict)   # group -> (d,) sum |x|
    sq_sum: Dict[str, torch.Tensor] = field(default_factory=dict)    # group -> (d,) sum x^2
    n_tokens: int = 0

    def col_norm(self, group):
        return self.sq_sum[group].clamp_min(0).sqrt()

    def mean_abs(self, group):
        return self.abs_sum[group] / max(self.n_tokens, 1)


@torch.no_grad()
def capture_first_layer_inputs(model, ids: torch.Tensor, batch_size: int, device="cuda"):
    """Run embeddings and capture layer-0 inputs and the layer kwargs (rotary cos/sin etc.)."""
    layers = model.model.layers
    cache = {"inps": [], "kwargs": None}

    class Catch(Exception):
        pass

    def pre_hook(mod, args, kwargs):
        cache["inps"].append(args[0] if args else kwargs["hidden_states"])
        if cache["kwargs"] is None:
            cache["kwargs"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise Catch

    h = layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        for s in range(0, ids.shape[0], batch_size):
            try:
                model(ids[s:s + batch_size].to(model.device), use_cache=False)
            except Catch:
                pass
    finally:
        h.remove()
    kw = cache["kwargs"]
    kw["use_cache"] = False
    kw["past_key_values"] = None
    return cache["inps"], kw


@torch.no_grad()
def run_layer(layer, inps: List[torch.Tensor], kwargs) -> List[torch.Tensor]:
    outs = []
    for x in inps:
        o = layer(x, **kwargs)
        outs.append(o[0] if isinstance(o, tuple) else o)
    return outs


@torch.no_grad()
def collect_layer_stats(layer, inps, kwargs, gram: bool = True) -> LayerStats:
    st = LayerStats()
    hooks = []
    rep = {"attn_in": layer.self_attn.q_proj, "o_in": layer.self_attn.o_proj,
           "mlp_in": layer.mlp.gate_proj, "down_in": layer.mlp.down_proj}

    def make(group):
        def hook(mod, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            if group not in st.abs_sum:
                d = x.shape[1]
                st.abs_sum[group] = torch.zeros(d, device=x.device)
                st.sq_sum[group] = torch.zeros(d, device=x.device)
                if gram:
                    st.gram[group] = torch.zeros(d, d, device=x.device)
            st.abs_sum[group] += x.abs().sum(0)
            st.sq_sum[group] += (x * x).sum(0)
            if gram:
                st.gram[group].addmm_(x.t(), x)
        return hook

    for g, m in rep.items():
        hooks.append(m.register_forward_pre_hook(make(g)))
    try:
        for x in inps:
            st.n_tokens += x.shape[0] * x.shape[1]
            layer(x, **kwargs)
    finally:
        for h in hooks:
            h.remove()
    return st


@torch.no_grad()
def layerwise_pipeline(model, ids: torch.Tensor, compress_fn: Optional[Callable], propagate: str = "compressed",
                       gram: bool = True, batch_size: int = 8, device="cuda", progress: bool = True):
    """Sequentially visit decoder blocks with calibration activations.

    compress_fn(layer_idx, layer, stats, ctx) -> dict (per-layer report) modifies ``layer`` in place;
    ctx = {"inps": block inputs, "kwargs": block kwargs, "outs": dense outputs (propagate='dense' only)}.
    propagate='compressed': next-layer inputs are outputs of the *compressed* block (Wanda convention).
    propagate='dense'     : next-layer inputs are outputs of the block *before* compression (AWQ convention:
                            AWQ propagates full-precision activations; with folded scales this equals dense).
    """
    model.config.use_cache = False
    inps, kwargs = capture_first_layer_inputs(model, ids, batch_size, device)
    reports = []
    for li, layer in enumerate(model.model.layers):
        stats = collect_layer_stats(layer, inps, kwargs, gram=gram)
        if propagate == "dense":
            outs = run_layer(layer, inps, kwargs)
        ctx = {"inps": inps, "kwargs": kwargs, "outs": outs if propagate == "dense" else None}
        rep = compress_fn(li, layer, stats, ctx) if compress_fn is not None else {}
        if propagate == "compressed":
            outs = run_layer(layer, inps, kwargs)
        reports.append(rep)
        del stats
        inps = outs
        if progress and (li % 7 == 6 or li == len(model.model.layers) - 1):
            print(f"    layer {li + 1}/{len(model.model.layers)} done", flush=True)
    del inps
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return reports


def rel_output_error(W: torch.Tensor, W_hat: torch.Tensor, G: torch.Tensor) -> Dict[str, float]:
    """||(W - W_hat) X||^2 / ||W X||^2 with G = X^T X (float32)."""
    W = W.float()
    D = W - W_hat.float()
    num = float(((D @ G) * D).sum())
    den = float(((W @ G) * W).sum())
    return {"abs_sq_err": num, "ref_sq_norm": den, "rel_err": num / max(den, 1e-30)}


# ----------------------------------------------------------------------------- pruning
def pruning_scores(W: torch.Tensor, method: str, col_norm: Optional[torch.Tensor] = None) -> torch.Tensor:
    Wa = W.detach().float().abs()
    if method == "magnitude":
        return Wa
    if method == "wanda":
        return Wa * col_norm.float()[None, :]
    raise ValueError(method)


def row_mask_from_scores(S: torch.Tensor, k_per_row) -> torch.Tensor:
    """Boolean mask of weights to ZERO: the k smallest scores in each row (stable, deterministic ties)."""
    dout, din = S.shape
    if isinstance(k_per_row, int):
        k = torch.full((dout,), k_per_row, device=S.device, dtype=torch.long)
    else:
        k = torch.as_tensor(k_per_row, device=S.device, dtype=torch.long)
    order = torch.argsort(S, dim=1, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(din, device=S.device).expand(dout, din).contiguous())
    return ranks < k[:, None]


def nm_mask_from_scores(S: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    """N:M (2:4) mask of weights to ZERO: in each group of m contiguous input columns keep the n largest."""
    dout, din = S.shape
    assert din % m == 0
    Sg = S.reshape(dout, din // m, m)
    keep_idx = torch.topk(Sg, n, dim=-1).indices
    keep = torch.zeros_like(Sg, dtype=torch.bool).scatter_(-1, keep_idx, True)
    return (~keep).reshape(dout, din)


def per_row_counts(total_zeros: int, dout: int, din: int) -> torch.Tensor:
    base, extra = divmod(int(total_zeros), dout)
    assert base + (1 if extra else 0) <= din
    k = torch.full((dout,), base, dtype=torch.long)
    k[:extra] += 1
    return k


# ----------------------------------------------------------------------------- quantization
def quantize_groups(W: torch.Tensor, bits: int, group_size: int = GROUP_SIZE):
    """Asymmetric uniform group quantizer. Returns (q uint8 [dout,din], scale fp16 [dout,ng], zero uint8 [dout,ng])."""
    dout, din = W.shape
    assert din % group_size == 0, "input dimension must be divisible by the group size (no padding needed here)"
    qmax = 2 ** bits - 1
    Wg = W.float().reshape(dout, din // group_size, group_size)
    wmax = Wg.amax(-1)
    wmin = Wg.amin(-1)
    scale = ((wmax - wmin).clamp_min(1e-5) / qmax).half()
    s = scale.float()
    zero = torch.clamp(torch.round(-wmin / s), 0, qmax)
    q = torch.clamp(torch.round(Wg / s[..., None]) + zero[..., None], 0, qmax)
    return q.to(torch.uint8).reshape(dout, din), scale, zero.to(torch.uint8)


def dequantize_groups(q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    dout, din = q.shape
    qg = q.float().reshape(dout, din // group_size, group_size)
    return ((qg - zero.float()[..., None]) * scale.float()[..., None]).reshape(dout, din)


def fake_quant(W: torch.Tensor, bits: int, group_size: int = GROUP_SIZE) -> torch.Tensor:
    q, s, z = quantize_groups(W, bits, group_size)
    return dequantize_groups(q, s, z, group_size)


def pack_bits(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack each row of an integer tensor (values < 2^bits) into a little-endian bit-stream of uint8."""
    rows, n = q.shape
    shifts = torch.arange(bits, device=q.device, dtype=torch.uint8)
    b = ((q[..., None] >> shifts) & 1).reshape(rows, n * bits)
    pad = (-b.shape[1]) % 8
    if pad:
        b = torch.cat([b, torch.zeros(rows, pad, dtype=b.dtype, device=b.device)], 1)
    b = b.reshape(rows, -1, 8).to(torch.int32)
    w = (1 << torch.arange(8, device=q.device, dtype=torch.int32))
    return (b * w).sum(-1).to(torch.uint8)


def unpack_bits(p: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    rows = p.shape[0]
    shifts = torch.arange(8, device=p.device, dtype=torch.uint8)
    b = ((p[..., None] >> shifts) & 1).reshape(rows, -1)[:, :n * bits].reshape(rows, n, bits).to(torch.int32)
    w = (1 << torch.arange(bits, device=p.device, dtype=torch.int32))
    return (b * w).sum(-1).to(torch.uint8)


def packed_tensor_bytes(dout: int, din: int, bits: int, group_size: int = GROUP_SIZE) -> int:
    """Analytic serialized size: packed payload + per-group metadata (fp16 scale + uint8 zero)."""
    return dout * math.ceil(din * bits / 8) + dout * math.ceil(din / group_size) * META_BYTES_PER_GROUP


@torch.no_grad()
def quantize_and_pack(W: torch.Tensor, bits: int, verify: bool = True):
    """Quantize, really pack, optionally verify the round trip; return (dequantized fp32, serialized bytes)."""
    q, s, z = quantize_groups(W, bits)
    packed = pack_bits(q, bits)
    nbytes = packed.numel() * packed.element_size() + s.numel() * s.element_size() + z.numel() * z.element_size()
    if verify:
        assert torch.equal(unpack_bits(packed, bits, W.shape[1]), q), "pack/unpack round trip failed"
        assert nbytes == packed_tensor_bytes(*W.shape, bits)
    return dequantize_groups(q, s, z), int(nbytes)


# ----------------------------------------------------------------------------- AWQ-style scaling
AWQ_GRID = [i / 20 for i in range(20)]  # alpha in {0, 0.05, ..., 0.95}  (AWQ default n_grid=20)


def awq_scales(x_mean_abs: torch.Tensor, alpha: float) -> torch.Tensor:
    s = x_mean_abs.float().clamp_min(1e-4).pow(alpha).clamp_min(1e-4)
    return s / (s.max() * s.min()).sqrt()


def _awq_loss(members: List[Tuple[torch.Tensor, int]], s: torch.Tensor, G: torch.Tensor) -> float:
    """Sum over members of ||W X - Q(W diag(s)) diag(1/s) X||^2."""
    tot = 0.0
    for W, b in members:
        Weff = fake_quant(W.float() * s[None, :], b) / s[None, :]
        D = W.float() - Weff
        tot += float(((D @ G) * D).sum())
    return tot


def awq_search(members: List[Tuple[torch.Tensor, int]], x_mean_abs: torch.Tensor, G: torch.Tensor,
               expand: Optional[Callable] = None, grid=AWQ_GRID):
    """Grid search alpha minimising calibration output MSE of the members (all share the scaled input).

    ``expand`` maps a reduced scale vector to the member input dimension (used for the GQA v->o fold).
    Returns (best_scale_reduced, best_alpha, losses_by_alpha).
    """
    losses = {}
    best = (None, None, float("inf"))
    for a in grid:
        s_red = awq_scales(x_mean_abs, a)
        s = expand(s_red) if expand else s_red
        L = _awq_loss(members, s, G)
        losses[a] = L
        if L < best[2]:
            best = (s_red, a, L)
    return best[0], best[1], losses


def gqa_head_map(n_heads: int, n_kv: int, head_dim: int, device) -> torch.Tensor:
    """o_proj input channel c (query head h, dim d)  ->  v_proj output channel (kv head h // (n_heads/n_kv), d)."""
    rep = n_heads // n_kv
    c = torch.arange(n_heads * head_dim, device=device)
    h, d = c // head_dim, c % head_dim
    return (h // rep) * head_dim + d


@torch.no_grad()
def awq_quantize_layer(layer, stats: LayerStats, bits: Dict[str, int], cfg, search: bool = True) -> Dict:
    """AWQ-style search + fold + group quantization for one Qwen2 decoder block.

    Folding (all algebraically exact in full precision):
      qkv   : input_layernorm.weight /= s ;  q,k,v columns *= s
      v->o  : v rows (and bias) /= s_v ;    o columns *= s_v[map]   (scale tied across GQA-repeated heads)
      gateup: post_attention_layernorm.weight /= s ; gate,up columns *= s
      up->dn: up rows /= s ;                down columns *= s
    With ``search=False`` all scales are 1 (=> plain Q1 quantization through identical code).
    """
    attn, mlp = layer.self_attn, layer.mlp
    dev = attn.q_proj.weight.device
    orig = {n: get_module(layer, n).weight.detach().float().clone() for n in PROJ_NAMES}
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    gmap = gqa_head_map(nh, nkv, hd, dev)
    rep = {"alpha": {}, "awq_loss": {}, "awq_loss_grid": {}}
    one = lambda d: torch.ones(d, device=dev)
    s_qkv, s_v, s_gu, s_dn = one(cfg.hidden_size), one(nkv * hd), one(cfg.hidden_size), one(cfg.intermediate_size)
    if search:
        s_qkv, a, L = awq_search([(orig["q_proj"], bits["q_proj"]), (orig["k_proj"], bits["k_proj"]), (orig["v_proj"], bits["v_proj"])],
                                 stats.mean_abs("attn_in"), stats.gram["attn_in"])
        rep["alpha"]["qkv"], rep["awq_loss"]["qkv"], rep["awq_loss_grid"]["qkv"] = a, L[a], L
        xo = stats.mean_abs("o_in").reshape(nh, hd)  # average |x| over the query heads sharing each kv head
        xo_red = xo.reshape(nkv, nh // nkv, hd).mean(1).reshape(-1)
        s_v, a, L = awq_search([(orig["o_proj"], bits["o_proj"])], xo_red, stats.gram["o_in"], expand=lambda s: s[gmap])
        rep["alpha"]["v_o"], rep["awq_loss"]["v_o"], rep["awq_loss_grid"]["v_o"] = a, L[a], L
        s_gu, a, L = awq_search([(orig["gate_proj"], bits["gate_proj"]), (orig["up_proj"], bits["up_proj"])],
                                stats.mean_abs("mlp_in"), stats.gram["mlp_in"])
        rep["alpha"]["gate_up"], rep["awq_loss"]["gate_up"], rep["awq_loss_grid"]["gate_up"] = a, L[a], L
        s_dn, a, L = awq_search([(orig["down_proj"], bits["down_proj"])], stats.mean_abs("down_in"), stats.gram["down_in"])
        rep["alpha"]["up_down"], rep["awq_loss"]["up_down"], rep["awq_loss_grid"]["up_down"] = a, L[a], L
    s_o = s_v[gmap]
    in_s = {"q_proj": s_qkv, "k_proj": s_qkv, "v_proj": s_qkv, "o_proj": s_o, "gate_proj": s_gu, "up_proj": s_gu, "down_proj": s_dn}
    out_s = {n: None for n in PROJ_NAMES}
    out_s["v_proj"], out_s["up_proj"] = s_v, s_dn
    # ---- fold scales (full precision computation, stored fp16)
    dt = attn.q_proj.weight.dtype
    if search:
        layer.input_layernorm.weight.data = (layer.input_layernorm.weight.float() / s_qkv).to(dt)
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.float() / s_gu).to(dt)
        if attn.v_proj.bias is not None:
            attn.v_proj.bias.data = (attn.v_proj.bias.float() / s_v).to(dt)
    scaled = {}
    for n in PROJ_NAMES:
        W = orig[n] * in_s[n][None, :]
        if out_s[n] is not None:
            W = W / out_s[n][:, None]
        scaled[n] = W
    # ---- quantize (really pack to verify bytes) and write dequantized fp16 weights
    rep["packed_bytes"], rep["rel_err"], rep["abs_err"], rep["bits"] = {}, {}, {}, dict(bits)
    for n in PROJ_NAMES:
        deq, nb = quantize_and_pack(scaled[n], bits[n])
        get_module(layer, n).weight.data = deq.to(dt)
        rep["packed_bytes"][n] = nb
        # effective original-domain weight for error measurement on original inputs
        Weff = deq / in_s[n][None, :]
        if out_s[n] is not None:
            Weff = Weff * out_s[n][:, None]
        e = rel_output_error(orig[n], Weff, stats.gram[INPUT_GROUP[n]])
        rep["rel_err"][n], rep["abs_err"][n] = e["rel_err"], e["abs_sq_err"]
    return rep


@torch.no_grad()
def awq_fp_equivalence_check(layer, stats: LayerStats, cfg, inps, kwargs, alpha: float = 0.5) -> Dict:
    """Apply AWQ folding with fixed alpha but NO rounding; compare block outputs with the unscaled block."""
    import copy

    ref = run_layer(layer, inps, kwargs)
    L2 = copy.deepcopy(layer)
    attn, mlp = L2.self_attn, L2.mlp
    dev = attn.q_proj.weight.device
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    gmap = gqa_head_map(nh, nkv, hd, dev)
    s_qkv = awq_scales(stats.mean_abs("attn_in"), alpha)
    xo = stats.mean_abs("o_in").reshape(nkv, nh // nkv, hd).mean(1).reshape(-1)
    s_v = awq_scales(xo, alpha)
    s_gu = awq_scales(stats.mean_abs("mlp_in"), alpha)
    s_dn = awq_scales(stats.mean_abs("down_in"), alpha)
    f32 = lambda m: m.weight.float()
    dt = attn.q_proj.weight.dtype
    L2.input_layernorm.weight.data = (L2.input_layernorm.weight.float() / s_qkv).to(dt)
    L2.post_attention_layernorm.weight.data = (L2.post_attention_layernorm.weight.float() / s_gu).to(dt)
    for m in (attn.q_proj, attn.k_proj, attn.v_proj):
        m.weight.data = (f32(m) * s_qkv[None]).to(dt)
    attn.v_proj.weight.data = (f32(attn.v_proj) / s_v[:, None]).to(dt)
    if attn.v_proj.bias is not None:
        attn.v_proj.bias.data = (attn.v_proj.bias.float() / s_v).to(dt)
    attn.o_proj.weight.data = (f32(attn.o_proj) * s_v[gmap][None]).to(dt)
    for m in (mlp.gate_proj, mlp.up_proj):
        m.weight.data = (f32(m) * s_gu[None]).to(dt)
    mlp.up_proj.weight.data = (f32(mlp.up_proj) / s_dn[:, None]).to(dt)
    mlp.down_proj.weight.data = (f32(mlp.down_proj) * s_dn[None]).to(dt)
    out = run_layer(L2, inps, kwargs)
    num = sum(float((a.float() - b.float()).pow(2).sum()) for a, b in zip(out, ref))
    den = sum(float(b.float().pow(2).sum()) for b in ref)
    mx = max(float((a.float() - b.float()).abs().max()) for a, b in zip(out, ref))
    del L2
    return {"alpha": alpha, "rel_sq_err_block_output": num / den, "max_abs_diff": mx}
