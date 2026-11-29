"""Task 2B: small decoder-only Transformers for multi-query associative recall (MQAR).

Architecture (identical for every attention operator; only the operator changes):
  learned token embedding (256 x 128) + fixed sinusoidal positions, 2 pre-LN blocks
  [LN -> attention (qkv 128->384, out 128->128, 4 heads x 32) -> residual ; LN -> MLP 128->512->128 (GELU) -> residual],
  final LN, linear classification head 128 -> 256 (full token vocabulary).
Query-position classification: cross-entropy only at the marked query positions against the value ID.

Attention operators
  dense      causal softmax (SDPA is_causal)
  window64   causal sliding window W=64: j in [i-63, i]          (explicit dense boolean mask -> SDPA)
  dilated    heads 0,1: window 64; heads 2,3: offsets {0,4,...,252} (64 positions)  (dense boolean mask)
  linear     causal ELU+1 linear attention, exact chunked recurrence (chunk 64; no T x T or prefix tensors)
  hybrid     B3 intervention: heads 0,1 window W=33 softmax, heads 2,3 ELU+1 linear (state-byte matched, see README)
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, D_MODEL, N_HEADS, D_HEAD, N_LAYERS, T_SEQ = 256, 128, 4, 32, 2, 256
VALUE_LO, VALUE_HI = 128, 192
HYBRID_WINDOW = 33
EPS = 1e-6


# ----------------------------------------------------------------------------- masks
_mask_cache: Dict = {}


def window_mask(T: int, W: int, device) -> torch.Tensor:
    key = ("w", T, W, str(device))
    if key not in _mask_cache:
        i = torch.arange(T, device=device)
        d = i[:, None] - i[None, :]
        _mask_cache[key] = (d >= 0) & (d < W)
    return _mask_cache[key]


def dilated_mask(T: int, device) -> torch.Tensor:
    """(H, T, T): heads 0-1 local W=64; heads 2-3 offsets {0,4,...,252}."""
    key = ("dil", T, str(device))
    if key not in _mask_cache:
        i = torch.arange(T, device=device)
        d = i[:, None] - i[None, :]
        local = (d >= 0) & (d < 64)
        dil = (d >= 0) & (d % 4 == 0) & (d <= 252)
        _mask_cache[key] = torch.stack([local, local, dil, dil])
    return _mask_cache[key]


# ----------------------------------------------------------------------------- linear attention
def elu1(x):
    return F.elu(x) + 1.0


def causal_linear_attention(q, k, v, chunk: int = 64):
    """Exact causal linear attention a_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps), S_t = sum_{j<=t} phi(k_j) v_j^T.

    Chunked evaluation: intra-chunk masked quadratic form + inter-chunk carried state (d x d per head).
    Persistent state per head: S (d_phi x d_v) and z (d_phi). Computed in fp32.
    """
    B, H, T, d = q.shape
    fq, fk, vv = elu1(q.float()), elu1(k.float()), v.float()
    S = torch.zeros(B, H, d, vv.shape[-1], device=q.device)
    z = torch.zeros(B, H, d, device=q.device)
    out = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        qc, kc, vc = fq[:, :, s:e], fk[:, :, s:e], vv[:, :, s:e]
        A = (qc @ kc.transpose(-1, -2)).tril()
        num = A @ vc + qc @ S
        den = A.sum(-1) + (qc * z[:, :, None, :]).sum(-1)
        out.append(num / (den[..., None] + EPS))
        S = S + kc.transpose(-1, -2) @ vc
        z = z + kc.sum(2)
    return torch.cat(out, 2).to(q.dtype)


def linear_attention_recurrent_reference(q, k, v):
    """Token-by-token recurrence (testing only)."""
    B, H, T, d = q.shape
    fq, fk = elu1(q.float()), elu1(k.float())
    S = torch.zeros(B, H, d, v.shape[-1], device=q.device)
    z = torch.zeros(B, H, d, device=q.device)
    outs = []
    for t in range(T):
        S = S + fk[:, :, t, :, None] * v.float()[:, :, t, None, :]
        z = z + fk[:, :, t]
        num = (fq[:, :, t, :, None] * S).sum(-2)
        den = (fq[:, :, t] * z).sum(-1, keepdim=True)
        outs.append(num / (den + EPS))
    return torch.stack(outs, 2)


# ----------------------------------------------------------------------------- operators
def attention_op(name: str, q, k, v):
    T = q.shape[2]
    if name == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if name.startswith("window"):
        W = int(name[len("window"):])
        return F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, W, q.device))
    if name == "dilated":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=dilated_mask(T, q.device)[None])
    if name == "linear":
        return causal_linear_attention(q, k, v)
    if name == "hybrid":
        a = F.scaled_dot_product_attention(q[:, :2], k[:, :2], v[:, :2], attn_mask=window_mask(T, HYBRID_WINDOW, q.device))
        b = causal_linear_attention(q[:, 2:], k[:, 2:], v[:, 2:])
        return torch.cat([a, b], 1)
    raise ValueError(name)


def sinusoidal(T, d):
    pos = torch.arange(T)[:, None].float()
    i = torch.arange(0, d, 2).float()
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(), nn.Linear(4 * D_MODEL, D_MODEL))

    def forward(self, x, op):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, N_HEADS, D_HEAD).permute(2, 0, 3, 1, 4)
        a = attention_op(op, q, k, v).transpose(1, 2).reshape(B, T, D_MODEL)
        x = x + self.proj(a)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, op: str, max_len: int = 8192):
        super().__init__()
        self.op = op
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.register_buffer("pe", sinusoidal(max_len, D_MODEL), persistent=False)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB)

    def forward(self, tokens=None, embeds=None, op: Optional[str] = None):
        op = op or self.op
        x = self.emb(tokens) if embeds is None else embeds
        x = x + self.pe[: x.shape[1]]
        for b in self.blocks:
            x = b(x, op)
        return self.head(self.ln_f(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- theory
def theoretical_costs(T: int = T_SEQ) -> Dict:
    """Attended (query,key) pairs per head per layer and persistent decode-state bytes per layer."""
    i = np.arange(T)
    pairs = {"dense": int((i + 1).sum()), "window64": int(np.minimum(i + 1, 64).sum()),
             "window33": int(np.minimum(i + 1, HYBRID_WINDOW).sum()),
             "dilated_offsets_head": int(sum(len([o for o in range(0, 253, 4) if o <= t]) for t in i))}
    pairs["dilated_model_mean_per_head"] = (2 * pairs["window64"] + 2 * pairs["dilated_offsets_head"]) / 4
    lin_state_elems = D_HEAD * D_HEAD + D_HEAD  # S and z per head
    state = {
        "dense_kv_fp32": 2 * T * N_HEADS * D_HEAD * 4,
        "window64_kv_fp32": 2 * 64 * N_HEADS * D_HEAD * 4,
        "dilated_kv_fp32": (2 * 64 * 2 * D_HEAD + 2 * 253 * 2 * D_HEAD) * 4,  # dilated heads must buffer 253 past positions
        "linear_state_fp32": N_HEADS * lin_state_elems * 4,
        "hybrid_linear_fp32_plus_local_kv_fp16": 2 * lin_state_elems * 4 + 2 * (2 * HYBRID_WINDOW * D_HEAD) * 2,
    }
    access = {"dense": "all preceding (<=T)", "window64": 64, "dilated": "heads0-1: 64 local; heads2-3: 64 at stride 4 (span 253)",
              "linear": "all preceding via fixed-size state", "hybrid": f"heads0-1: {HYBRID_WINDOW} local; heads2-3: fixed state"}
    return {"T": T, "attended_pairs_per_head_per_layer": pairs, "persistent_state_bytes_per_layer": state,
            "candidate_positions_per_query": access,
            "receptive_field_limit_two_layers": {"window64": 2 * 63, "window33": 2 * 32}}


# ----------------------------------------------------------------------------- data
def load_generator(data_root):
    import importlib.util

    spec = importlib.util.spec_from_file_location("mqar_generator", str(data_root / "scripts" / "mqar_generator.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def examples_to_arrays(exs: List[dict], kmax: int = 16):
    N = len(exs)
    tok = np.zeros((N, T_SEQ), np.uint8)          # vocabulary of 256 -> uint8 (cast to int64 at use)
    qpos = np.full((N, kmax), -1, np.int16)
    ans = np.full((N, kmax), -1, np.int16)
    dist = np.full((N, kmax), -1, np.int16)
    src = np.full((N, kmax), -1, np.int16)
    K = np.zeros(N, np.int16)
    for i, e in enumerate(exs):
        k = e["K"]
        tok[i] = e["tokens"]
        qpos[i, :k], ans[i, :k], dist[i, :k], src[i, :k] = e["query_positions"], e["answer_ids"], e["distances"], e["source_positions"]
        K[i] = k
        assert all(d == p - s for d, p, s in zip(e["distances"], e["query_positions"], e["source_positions"]))
    return {"tokens": tok, "qpos": qpos, "ans": ans, "dist": dist, "src": src, "K": K}


def batch_loss_and_logits(model, tokens, qpos, ans, op=None):
    logits = model(tokens, op=op)  # (B, T, V)
    valid = qpos >= 0
    b_idx = torch.arange(tokens.shape[0], device=tokens.device)[:, None].expand_as(qpos)
    sel = logits[b_idx[valid], qpos[valid]]  # (n_queries, V)
    loss = F.cross_entropy(sel.float(), ans[valid])
    return loss, sel, valid


@torch.no_grad()
def evaluate(model, arrays: Dict[str, np.ndarray], device, op=None, batch: int = 256) -> Dict:
    """Per-query correctness (label-space argmax over value IDs 128-191, and full-vocabulary argmax)."""
    model.eval()
    N = len(arrays["tokens"])
    corr_v, corr_f, losses = [], [], []
    for s in range(0, N, batch):
        t = torch.as_tensor(arrays["tokens"][s:s + batch], device=device).long()
        q = torch.as_tensor(arrays["qpos"][s:s + batch], device=device).long()
        a = torch.as_tensor(arrays["ans"][s:s + batch], device=device).long()
        loss, sel, valid = batch_loss_and_logits(model, t, q, a, op)
        av = a[valid]
        corr_v.append((sel[:, VALUE_LO:VALUE_HI].argmax(-1) + VALUE_LO == av).cpu().numpy())
        corr_f.append((sel.argmax(-1) == av).cpu().numpy())
        losses.append(F.cross_entropy(sel.float(), av, reduction="none").cpu().numpy())
    valid = arrays["qpos"] >= 0
    model.train()
    return {"correct_value_space": np.concatenate(corr_v), "correct_full_vocab": np.concatenate(corr_f),
            "loss": np.concatenate(losses), "distance": arrays["dist"][valid].astype(np.int64),
            "K": np.repeat(arrays["K"], valid.sum(1)).astype(np.int64),
            "seq_index": np.repeat(np.arange(N), valid.sum(1))}


DIST_BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


def summarize_eval(ev: Dict, regimes: np.ndarray) -> Dict:
    """regimes: per-query regime labels. Aggregates accuracy across supervised query positions."""
    out = {}
    c = ev["correct_value_space"]
    for K in (4, 8, 16):
        for reg in ("near", "far", "mixed"):
            m = (ev["K"] == K) & (regimes == reg)
            if m.any():
                out[f"K{K}_{reg}"] = {"acc": float(c[m].mean()), "acc_full_vocab": float(ev["correct_full_vocab"][m].mean()),
                                      "loss": float(ev["loss"][m].mean()), "n_queries": int(m.sum())}
        for lo, hi in DIST_BINS:
            m = (ev["K"] == K) & (ev["distance"] >= lo) & (ev["distance"] < hi)
            if m.any():
                out[f"K{K}_dist[{lo},{hi})"] = {"acc": float(c[m].mean()), "n_queries": int(m.sum())}
    return out
