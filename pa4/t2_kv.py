"""Task 2C: pretrained KV-cache compression for Qwen2.5-1.5B-Instruct (FP16, SDPA, greedy decoding).

Cache editing preserves the original absolute rotary positions: cached keys are already rotated, new tokens are
fed with explicit ``position_ids`` equal to their original absolute positions, while ``cache_position`` counts the
*physical* cache length (consistent physical indexing when appending after eviction).

Byte conventions (per case, measured at the pre-question context cache, length L):
  FP16 position              : 2 (K,V) x n_layers x H_kv x d_h x 2 B
  INT-b group of 64 elements : 64*b/8 payload + FP16 scale + FP16 offset (4 B)
  channel-wise-K layout      : K groups = 64 consecutive *tokens* of one channel; V groups = 64 consecutive channels of one token
  token-wise layout          : K and V groups = 64 consecutive channels of one token
  trailing r = L mod 64 tokens stay FP16 for K and V (both layouts) -> identical byte count:
      M_b(L) = 2 n_l H_kv d_h [ floor(L/64)(64b/8 + 4) + 2 (L mod 64) ]
  eviction / hybrid FP16 positions also store a uint16 position index (2 B each), shared across layers/heads.
Zero-point handling: offset = group minimum stored in FP16 (no integer zero point); scale = (max-min)/(2^b-1) in FP16;
q = clamp(round((x - offset)/scale), 0, 2^b-1); x_hat = q*scale + offset.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

GROUP = 64
N_SINK, N_RECENT = 8, 64
POOL_KERNEL = 7  # SnapKV-style max-pooling of importance scores (fixed a priori, not tuned)
INDEX_BYTES = 2  # uint16 position index


# ============================================================================ prompts
def build_prompt(tok, case: dict) -> Dict:
    prompt = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    q_char = prompt.rindex("QUESTION_BEGIN")
    boundary = next(i for i, (s, e) in enumerate(offs) if e > q_char)
    u0 = prompt.index(case["user_text"])
    es, ee = u0 + case["evidence_char_start"], u0 + case["evidence_char_end"]
    ev = [i for i, (s, e) in enumerate(offs) if s < ee and e > es and e > s]
    assert ev and max(ev) < boundary, "evidence must lie in the pre-question context"
    return {"ids": ids, "Lc": boundary, "Lq": len(ids) - boundary, "L_total": len(ids), "evidence_tokens": ev, "prompt_text": prompt}


FIVE = re.compile(r"\d{5}")


def extract_code(text: str) -> Optional[str]:
    m = FIVE.search(text)
    return m.group(0) if m else None


# ============================================================================ cache helpers
def cache_from_tensors(kv: List[Tuple[torch.Tensor, torch.Tensor]]):
    from transformers import DynamicCache

    return DynamicCache(ddp_cache_data=[(k, v) for k, v in kv])


def cache_tensors(cache) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    return [(l.keys, l.values) for l in cache.layers]


def clone_cache(cache):
    return cache_from_tensors([(k.clone(), v.clone()) for k, v in cache_tensors(cache)])


def phys_len(cache) -> int:
    return cache.layers[0].keys.shape[-2]


@torch.no_grad()
def forward_tokens(model, cache, tokens: Sequence[int], abs_start: int):
    """Append ``tokens`` at absolute positions abs_start.. with physical cache positions continuing the cache."""
    dev = model.device
    n = len(tokens)
    p = phys_len(cache)
    ids = torch.tensor([list(tokens)], device=dev)
    pos = torch.arange(abs_start, abs_start + n, device=dev)[None]
    cpos = torch.arange(p, p + n, device=dev)
    return model(input_ids=ids, position_ids=pos, cache_position=cpos, past_key_values=cache, use_cache=True).logits


@torch.no_grad()
def prefill(model, ids: Sequence[int], logits_to_keep: int = 1):
    """Prefill the cache. Only the last ``logits_to_keep`` positions get full-vocabulary logits (a 4,096-token context
    with all 151,936-way logits would need ~1.2 GB in FP16 / ~2.5 GB in FP32)."""
    from transformers import DynamicCache

    cache = DynamicCache()
    logits = model(input_ids=torch.tensor([list(ids)], device=model.device), past_key_values=cache, use_cache=True,
                   logits_to_keep=logits_to_keep).logits
    return cache, logits


@torch.no_grad()
def greedy_generate(model, cache, suffix: Sequence[int], abs_start: int, max_new: int, eos_ids: Sequence[int],
                    after_append=None, timings: Optional[dict] = None):
    """Feed the question suffix, then greedy-decode. ``after_append(cache)`` runs after every forward (streaming quant)."""
    from .common import cuda_sync

    cuda_sync(); t0 = time.perf_counter()
    logits = forward_tokens(model, cache, suffix, abs_start)
    if after_append:
        after_append(cache)
    cuda_sync(); t1 = time.perf_counter()
    first_logits = logits[0, -1].float()
    nxt = int(first_logits.argmax())
    out = [nxt]
    pos = abs_start + len(suffix)
    while len(out) < max_new and out[-1] not in eos_ids:
        logits = forward_tokens(model, cache, [out[-1]], pos)
        if after_append:
            after_append(cache)
        pos += 1
        out.append(int(logits[0, -1].argmax()))
    cuda_sync(); t2 = time.perf_counter()
    if timings is not None:
        timings["suffix_prefill_s"] = t1 - t0
        timings["decode_s"] = t2 - t1
        timings["decode_steps"] = len(out) - 1
    return out, first_logits


@torch.no_grad()
def teacher_forced_logprobs(model, cache, suffix: Sequence[int], answer: Sequence[int], abs_start: int, after_append=None):
    """Log-probs (fp32, [len(answer), V]) of the positions predicting each answer token, given suffix (+answer prefix)."""
    toks = list(suffix) + list(answer[:-1])
    logits = forward_tokens(model, cache, toks, abs_start)
    if after_append:
        after_append(cache)
    sel = logits[0, len(suffix) - 1:len(suffix) - 1 + len(answer)].float()
    return torch.log_softmax(sel, -1)


# ============================================================================ byte accounting
@dataclass
class KVShape:
    n_layers: int
    n_kv: int
    d_head: int

    @property
    def fp16_token_bytes(self):
        return 4 * self.n_layers * self.n_kv * self.d_head

    @property
    def channels(self):
        return 2 * self.n_layers * self.n_kv * self.d_head  # K and V channels

    def int_block_bytes(self, bits):  # one complete 64-token block, all layers/heads, K and V
        return self.channels * (GROUP * bits // 8 + 4)

    def M_b(self, L, bits):
        return self.channels * ((L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP))

    def M16(self, L):
        return 2 * self.channels * L


def eviction_keep_count(shape: KVShape, L: int, budget: int) -> int:
    n = budget // (shape.fp16_token_bytes + INDEX_BYTES)
    return int(min(n, L))


def hybrid_split(shape: KVShape, L: int, budget: int, low_bits: int = 2) -> Tuple[int, int]:
    """Smallest number g of INT-low 64-position groups (=> largest FP16 set) that fits the budget."""
    for g in range(0, L // GROUP + 1):
        n16 = L - GROUP * g
        b = n16 * (shape.fp16_token_bytes + INDEX_BYTES) + g * shape.int_block_bytes(low_bits)
        if b <= budget:
            if n16 < N_SINK + N_RECENT:
                raise RuntimeError("budget too small for sink+recent FP16 safeguards")
            return n16, g
    raise RuntimeError("hybrid cannot meet budget")


# ============================================================================ quantization + packing
def _quant_lastdim(x: torch.Tensor, bits: int):
    """Groups are the last dimension (size 64). Returns (q uint8, scale fp16, offset fp16, x_hat in x.dtype)."""
    qmax = 2 ** bits - 1
    xf = x.float()
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    scale = ((mx - mn) / qmax).clamp_min(1e-6).half()
    off = mn.half()
    q = torch.clamp(torch.round((xf - off.float()) / scale.float()), 0, qmax)
    xh = (q * scale.float() + off.float()).to(x.dtype)
    return q.to(torch.uint8), scale, off, xh


def quant_tokenwise(x: torch.Tensor, bits: int):
    """x: (B,H,T,d) -> groups of 64 consecutive channels per token."""
    B, H, T, d = x.shape
    q, s, o, xh = _quant_lastdim(x.reshape(B, H, T, d // GROUP, GROUP), bits)
    return q, s, o, xh.reshape(B, H, T, d)


def quant_channelwise(x: torch.Tensor, bits: int):
    """x: (B,H,T,d) with T a multiple of 64 -> groups of 64 consecutive tokens per channel."""
    B, H, T, d = x.shape
    assert T % GROUP == 0
    xt = x.reshape(B, H, T // GROUP, GROUP, d).transpose(-1, -2)  # (B,H,nb,d,64)
    q, s, o, xh = _quant_lastdim(xt, bits)
    return q, s, o, xh.transpose(-1, -2).reshape(B, H, T, d)


def pack_nbit(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 values (<2^bits, bits in {2,4,8}) along the last dim (size divisible by 8/bits)."""
    if bits == 8:
        return q.contiguous()
    per = 8 // bits
    qs = q.reshape(*q.shape[:-1], q.shape[-1] // per, per).to(torch.int32)
    sh = torch.arange(per, device=q.device, dtype=torch.int32) * bits
    return (qs << sh).sum(-1).to(torch.uint8)


def unpack_nbit(p: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return p
    per = 8 // bits
    sh = torch.arange(per, device=p.device, dtype=torch.int32) * bits
    return ((p.to(torch.int32)[..., None] >> sh) & (2 ** bits - 1)).reshape(*p.shape[:-1], p.shape[-1] * per).to(torch.uint8)


@torch.no_grad()
def pack_layer(K: torch.Tensor, V: torch.Tensor, bits: int, layout: str) -> Dict[str, torch.Tensor]:
    """Serialize one layer's (B,H,T,d) K/V: complete 64-token blocks quantized, trailing r tokens FP16."""
    T = K.shape[2]
    Tq = (T // GROUP) * GROUP
    out = {}
    if layout == "channelK_tokenV":
        qk, sk, ok, _ = quant_channelwise(K[:, :, :Tq], bits)
    else:
        qk, sk, ok, _ = quant_tokenwise(K[:, :, :Tq], bits)
    qv, sv, ov, _ = quant_tokenwise(V[:, :, :Tq], bits)
    out.update(k_payload=pack_nbit(qk, bits), k_scale=sk, k_off=ok, v_payload=pack_nbit(qv, bits), v_scale=sv, v_off=ov,
               k_resid=K[:, :, Tq:].half().contiguous(), v_resid=V[:, :, Tq:].half().contiguous())
    return out


@torch.no_grad()
def unpack_layer(p: Dict[str, torch.Tensor], bits: int, layout: str, dtype=torch.float16) -> Tuple[torch.Tensor, torch.Tensor]:
    qk = unpack_nbit(p["k_payload"], bits).float()
    kh = qk * p["k_scale"].float() + p["k_off"].float()
    qv = unpack_nbit(p["v_payload"], bits).float()
    vh = qv * p["v_scale"].float() + p["v_off"].float()
    if layout == "channelK_tokenV":
        B, H, nb, d, g = kh.shape
        K = kh.transpose(-1, -2).reshape(B, H, nb * g, d)
    else:
        B, H, T, ng, g = kh.shape
        K = kh.reshape(B, H, T, ng * g)
    B, H, T, ng, g = vh.shape
    V = vh.reshape(B, H, T, ng * g)
    return torch.cat([K.to(dtype), p["k_resid"].to(dtype)], 2), torch.cat([V.to(dtype), p["v_resid"].to(dtype)], 2)


def serialized_bytes(packed_layers: List[Dict[str, torch.Tensor]]) -> int:
    return int(sum(t.numel() * t.element_size() for p in packed_layers for t in p.values()))


# ============================================================================ importance scores
@torch.no_grad()
def question_importance(model, cache, suffix: Sequence[int], Lc: int, pool: int = POOL_KERNEL) -> Tuple[torch.Tensor, dict]:
    """SnapKV-inspired (simplified) question-aware scores, shared across layers and heads.

    Runs the question suffix with the ordinary SDPA model on the full context cache, captures every layer's query
    projection, applies the same rotary embedding, and computes masked FP32 softmax attention against the cached
    rotary-positioned keys. Attention mass from all question queries/heads/layers onto each context position is summed
    and max-pooled (kernel 7). The cache is cropped back to the context length afterwards.
    Never receives the answer code or evidence coordinates.
    """
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

    cfg = model.config
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    caught = {}
    hooks = [layer.self_attn.q_proj.register_forward_hook(lambda m, i, o, li=li: caught.__setitem__(li, o.detach()))
             for li, layer in enumerate(model.model.layers)]
    try:
        forward_tokens(model, cache, suffix, Lc)
    finally:
        for h in hooks:
            h.remove()
    Lq = len(suffix)
    dev = model.device
    pos = torch.arange(Lc, Lc + Lq, device=dev)[None]
    imp = torch.zeros(Lc, device=dev, dtype=torch.float32)
    per_layer = []
    for li, layer in enumerate(model.model.layers):
        q = caught[li].view(1, Lq, nh, hd).transpose(1, 2)
        cos, sin = model.model.rotary_emb(q, pos)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k = repeat_kv(cache.layers[li].keys, nh // nkv)  # (1, nh, Lc+Lq, hd), rotary already applied
        s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(hd)
        qi = torch.arange(Lq, device=dev)[:, None] + Lc
        kj = torch.arange(k.shape[2], device=dev)[None, :]
        s = s.masked_fill(kj > qi, float("-inf"))
        p = torch.softmax(s, -1)[..., :Lc]  # attention mass on context positions
        layer_imp = p.sum((0, 1, 2))
        per_layer.append(float(layer_imp.sum()))
        imp += layer_imp
    cache.crop(Lc)
    if pool and pool > 1:
        imp = F.max_pool1d(imp[None, None], pool, stride=1, padding=pool // 2)[0, 0, :Lc]
    return imp, {"attention_mass_on_context_per_layer": per_layer}


# ============================================================================ policies
def _select(imp: Optional[torch.Tensor], L: int, n_keep: int, rule: str) -> torch.Tensor:
    base = set(range(min(N_SINK, L))) | set(range(max(0, L - N_RECENT), L))
    if n_keep <= len(base):
        raise RuntimeError("budget smaller than the fixed safeguards")
    rest = [i for i in range(L) if i not in base]
    need = n_keep - len(base)
    if rule == "recent":
        extra = rest[-need:] if need > 0 else []
    elif rule == "importance":
        r = torch.tensor(rest, device=imp.device)
        top = torch.topk(imp[r], min(need, len(rest))).indices
        extra = r[top].tolist()
    else:
        raise ValueError(rule)
    return torch.tensor(sorted(base | set(extra)), dtype=torch.long)


@torch.no_grad()
def apply_policy(name: str, full_cache, L: int, shape: KVShape, budget: int, imp: Optional[torch.Tensor]):
    """Returns (cache, info, after_factory). ``full_cache`` is not modified.

    ``after_factory()`` (or None) returns a fresh per-path hook that quantizes newly completed blocks.
    """
    kv = cache_tensors(full_cache)
    dev = kv[0][0].device
    info = {"policy": name, "L_context": L, "budget_bytes": budget}
    after = None
    if name == "fp16_full":
        cache = clone_cache(full_cache)
        info.update(bytes=shape.M16(L), fp16_positions=L, retained_idx=None)
    elif name in ("evict_sink_recent", "evict_question"):
        n = eviction_keep_count(shape, L, budget)
        idx = _select(imp, L, n, "recent" if name == "evict_sink_recent" else "importance").to(dev)
        cache = cache_from_tensors([(k.index_select(2, idx).contiguous(), v.index_select(2, idx).contiguous()) for k, v in kv])
        info.update(bytes=len(idx) * (shape.fp16_token_bytes + INDEX_BYTES), fp16_positions=len(idx), retained_idx=idx.cpu().numpy())
    elif name in ("int4_tokenwise", "int4_channelK_tokenV"):
        layout = "tokenK_tokenV" if name == "int4_tokenwise" else "channelK_tokenV"
        packed = [pack_layer(k, v, 4, layout) for k, v in kv]
        nbytes = serialized_bytes(packed)
        assert nbytes == shape.M_b(L, 4), (nbytes, shape.M_b(L, 4))
        cache = cache_from_tensors([unpack_layer(p, 4, layout) for p in packed])
        info.update(bytes=nbytes, fp16_positions=L % GROUP, retained_idx=None, layout=layout)
        n_q0 = (L // GROUP) * GROUP

        def after(layout=layout, n_q0=n_q0):
            """Factory: fresh streaming state per decoding path (quantize newly completed 64-token blocks)."""
            state = {"n_q": n_q0}

            def fn(c):
                P = phys_len(c)
                while P - state["n_q"] >= GROUP:
                    s, e = state["n_q"], state["n_q"] + GROUP
                    for lay in c.layers:
                        Kb, Vb = lay.keys[:, :, s:e], lay.values[:, :, s:e]
                        kh = (quant_channelwise(Kb, 4) if layout == "channelK_tokenV" else quant_tokenwise(Kb, 4))[3]
                        vh = quant_tokenwise(Vb, 4)[3]
                        lay.keys[:, :, s:e] = kh
                        lay.values[:, :, s:e] = vh
                    state["n_q"] = e
            return fn
    elif name == "hybrid_q_int2":
        n16, g = hybrid_split(shape, L, budget, 2)
        idx16 = _select(imp, L, n16, "importance").to(dev)
        mask16 = torch.zeros(L, dtype=torch.bool, device=dev)
        mask16[idx16] = True
        low = (~mask16).nonzero().squeeze(1)
        assert low.numel() == g * GROUP
        new = []
        nbytes = len(idx16) * (shape.fp16_token_bytes + INDEX_BYTES)
        for k, v in kv:
            k2, v2 = k.clone(), v.clone()
            if g > 0:
                Kl, Vl = k.index_select(2, low), v.index_select(2, low)
                qk, sk, ok, kh = quant_channelwise(Kl, 2)
                qv, sv, ov, vh = quant_tokenwise(Vl, 2)
                pk, pv = pack_nbit(qk, 2), pack_nbit(qv, 2)
                nbytes += sum(t.numel() * t.element_size() for t in (pk, sk, ok, pv, sv, ov))
                k2[:, :, low], v2[:, :, low] = kh, vh
            new.append((k2, v2))
        expected = len(idx16) * (shape.fp16_token_bytes + INDEX_BYTES) + g * shape.int_block_bytes(2)
        assert nbytes == expected, (nbytes, expected)
        cache = cache_from_tensors(new)
        info.update(bytes=nbytes, fp16_positions=len(idx16), int2_positions=int(low.numel()), int2_groups=g,
                    retained_idx=idx16.cpu().numpy())
    else:
        raise ValueError(name)
    if name not in ("fp16_full", "evict_sink_recent", "evict_question"):
        # reconstruction error of the stored context cache, K and V separately (relative squared Frobenius, all layers)
        ek = sum(float((a.float() - b.float()).pow(2).sum()) for (a, _), (b, _) in zip(cache_tensors(cache), kv))
        ev = sum(float((a.float() - b.float()).pow(2).sum()) for (_, a), (_, b) in zip(cache_tensors(cache), kv))
        nk = sum(float(b.float().pow(2).sum()) for b, _ in kv)
        nv = sum(float(b.float().pow(2).sum()) for _, b in kv)
        info["k_rel_sq_err"], info["v_rel_sq_err"] = ek / nk, ev / nv
    info["fraction_of_fp16_bytes"] = info["bytes"] / shape.M16(L)
    info["within_budget"] = info["bytes"] <= budget or name == "fp16_full"
    return cache, info, after


def kl(p_logp: torch.Tensor, q_logp: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, both log-prob tensors (fp32)."""
    return (p_logp.exp() * (p_logp - q_logp)).sum(-1)
