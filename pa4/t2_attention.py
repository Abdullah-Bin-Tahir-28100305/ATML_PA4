"""Task 2A: exact causal attention implementations.

dense_attention        explicit QK^T, causal mask, stable softmax (fp32), @V   -> materialises L x L scores
tiled_attention        online-softmax over key tiles; written with plain differentiable ops, so autograd
                       stores every tile's intermediates (reported limitation)
TiledAttentionFn       same exact forward under no_grad storing only O and the row log-sum-exp, plus a
                       hand-written tiled *recomputation* backward (FlashAttention-2 style algebra) - still
                       Python loops over tiles, not a fused kernel
sdpa                   torch.nn.functional.scaled_dot_product_attention with a forced or default backend
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F


def dense_attention(q, k, v, causal: bool = True, mask: Optional[torch.Tensor] = None):
    """q,k,v: (B,H,L,d). Scores in the input dtype, softmax in fp32 (stable max-subtraction), output in input dtype.

    ``mask``: optional boolean (L_q, L_k) or broadcastable; True = attend.  Fully masked rows return 0.
    """
    d = q.shape[-1]
    s = (q @ k.transpose(-1, -2)).float() / math.sqrt(d)
    Lq, Lk = s.shape[-2:]
    allow = torch.ones(Lq, Lk, dtype=torch.bool, device=q.device)
    if causal:
        allow = torch.tril(allow, diagonal=Lk - Lq)
    if mask is not None:
        allow = allow & mask
    s = s.masked_fill(~allow, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    l = p.sum(-1, keepdim=True)
    p = torch.where(l > 0, p / l.clamp_min(1e-30), torch.zeros_like(p))
    return (p.to(v.dtype) @ v)


def _tile_forward(q, k, v, bq: int, bk: int):
    """Exact causal online-softmax forward; fp32 running max m, normaliser l, accumulator o.
    Returns (out in q.dtype, lse fp32 (B,H,L))."""
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    outs, lses = [], []
    for qs in range(0, L, bq):
        qe = min(L, qs + bq)
        qb = q[:, :, qs:qe]
        m = torch.full((B, H, qe - qs), float("-inf"), device=q.device)
        l = torch.zeros(B, H, qe - qs, device=q.device)
        o = torch.zeros(B, H, qe - qs, d, device=q.device)
        qi = torch.arange(qs, qe, device=q.device)
        for ks in range(0, qe, bk):  # causal: key tiles beyond the last query of the tile are skipped
            ke = min(L, ks + bk)
            s = (qb @ k[:, :, ks:ke].transpose(-1, -2)).float() * scale
            if ke - 1 > qs:  # tile intersects the diagonal -> mask future keys
                kj = torch.arange(ks, ke, device=q.device)
                s = s.masked_fill(kj[None, :] > qi[:, None], float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - m_new[..., None])
            alpha = torch.exp(m - m_new)
            l = alpha * l + p.sum(-1)
            o = alpha[..., None] * o + p @ v[:, :, ks:ke].float()
            m = m_new
        outs.append((o / l[..., None]).to(q.dtype))
        lses.append(m + torch.log(l))
    return torch.cat(outs, 2), torch.cat(lses, 2)


def tiled_attention(q, k, v, block_q: int = 128, block_k: int = 128):
    """Differentiable via autograd (stores all tile intermediates)."""
    return _tile_forward(q, k, v, block_q, block_k)[0]


class TiledAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bq: int = 128, bk: int = 128):
        with torch.no_grad():
            out, lse = _tile_forward(q, k, v, bq, bk)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.bq, ctx.bk = bq, bk
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        bq, bk = ctx.bq, ctx.bk
        B, H, L, d = q.shape
        scale = 1.0 / math.sqrt(d)
        dq = torch.zeros(B, H, L, d, device=q.device)
        dk = torch.zeros(B, H, L, d, device=q.device)
        dv = torch.zeros(B, H, L, d, device=q.device)
        D = (dout.float() * out.float()).sum(-1)  # rowsum(dO * O)
        for qs in range(0, L, bq):
            qe = min(L, qs + bq)
            qb = q[:, :, qs:qe].float()
            dob = dout[:, :, qs:qe].float()
            lb = lse[:, :, qs:qe]
            Db = D[:, :, qs:qe]
            qi = torch.arange(qs, qe, device=q.device)
            for ks in range(0, qe, bk):
                ke = min(L, ks + bk)
                kb, vb = k[:, :, ks:ke].float(), v[:, :, ks:ke].float()
                s = (qb @ kb.transpose(-1, -2)) * scale
                if ke - 1 > qs:
                    kj = torch.arange(ks, ke, device=q.device)
                    s = s.masked_fill(kj[None, :] > qi[:, None], float("-inf"))
                p = torch.exp(s - lb[..., None])
                dv[:, :, ks:ke] += p.transpose(-1, -2) @ dob
                dp = dob @ vb.transpose(-1, -2)
                ds = p * (dp - Db[..., None])
                dq[:, :, qs:qe] += (ds @ kb) * scale
                dk[:, :, ks:ke] += (ds.transpose(-1, -2) @ qb) * scale
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None


def tiled_attention_recompute(q, k, v, block_q: int = 128, block_k: int = 128):
    return TiledAttentionFn.apply(q, k, v, block_q, block_k)


# ----------------------------------------------------------------------------- SDPA
def _backend_enum(name: str):
    from torch.nn.attention import SDPBackend

    return {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH,
            "cudnn": getattr(SDPBackend, "CUDNN_ATTENTION", None)}[name]


def sdpa(q, k, v, backend: Optional[str] = None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import sdpa_kernel

    be = _backend_enum(backend)
    if be is None:
        raise RuntimeError(f"backend {backend} not available in this torch")
    with sdpa_kernel(be):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def sdpa_default_choice(q, k, v) -> str:
    """Backend PyTorch's dispatcher would select (private API, recorded when available)."""
    try:
        from torch.nn.attention import SDPBackend

        idx = torch._fused_sdp_choice(q, k, v, None, 0.0, True)
        return SDPBackend(idx).name
    except Exception as e:  # pragma: no cover
        return f"unknown ({type(e).__name__})"
