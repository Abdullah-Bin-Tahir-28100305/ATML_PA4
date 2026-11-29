"""Task 1 resource accounting: storage representations and measured latency / memory.

All compressed weights are executed as *dense FP16* tensors (zeros or dequantized values) because no
sparse/low-bit kernel is used in the main evaluation.  Storage numbers are therefore *estimated packed /
serialized sizes*, reported separately from *measured* GPU latency and memory.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch

from .common import cuda_sync, peak_memory, time_fn
from .t1_compress import eligible_linears, parameter_accounting, packed_tensor_bytes, unit_key

HEADER_BYTES_PER_TENSOR = 1  # bit-width code per eligible tensor (identical for all quantized variants)


def excluded_fp16_bytes(model) -> int:
    acc = parameter_accounting(model)
    return 2 * acc["n_excluded_unique"]


@torch.no_grad()
def weight_statistics(model) -> Dict:
    nnz = n = 0
    per = {}
    for i, name, m in eligible_linears(model):
        w = m.weight
        z = int((w == 0).sum())
        per[unit_key(i, name)] = {"numel": w.numel(), "zeros": z}
        nnz += w.numel() - z
        n += w.numel()
    return {"eligible_numel": n, "eligible_nonzeros": nnz, "eligible_zero_fraction": 1 - nnz / n, "per_unit_zeros": per}


def storage_dense_fp16(model) -> Dict:
    acc = parameter_accounting(model)
    elig = 2 * acc["n_eligible"]
    exc = 2 * acc["n_excluded_unique"]
    return {"representation": "dense FP16 (tied embedding/LM head counted once)", "eligible_bytes": elig,
            "excluded_bytes": exc, "total_bytes": elig + exc, "bits_per_eligible_weight": 16.0}


def storage_sparse_bitmask_fp16(model, wstats: Dict) -> Dict:
    """Specified unstructured format: 1 mask bit per eligible weight + 16 bits per nonzero, byte-aligned per tensor."""
    elig = 0
    for u, r in wstats["per_unit_zeros"].items():
        nnz = r["numel"] - r["zeros"]
        elig += math.ceil(r["numel"] / 8) + 2 * nnz
    exc = excluded_fp16_bytes(model)
    n = wstats["eligible_numel"]
    return {"representation": "bitmask(1 bit/weight, byte-aligned per tensor) + FP16 nonzeros", "eligible_bytes": elig,
            "excluded_bytes": exc, "total_bytes": elig + exc, "bits_per_eligible_weight": 8 * elig / n}


def storage_quantized(model, per_unit_bits: Dict[str, int], per_unit_packed: Optional[Dict[str, int]] = None) -> Dict:
    """Packed integers + per-group fp16 scale + uint8 zero + 1-byte bit-width header per tensor + FP16 excluded params."""
    elig = 0
    n = 0
    nominal_bits = 0
    for i, name, m in eligible_linears(model):
        u = unit_key(i, name)
        b = per_unit_bits[u]
        analytic = packed_tensor_bytes(*m.weight.shape, b)
        if per_unit_packed is not None:
            assert per_unit_packed[u] == analytic, f"serialized bytes differ from analytic formula for {u}"
        elig += analytic + HEADER_BYTES_PER_TENSOR
        n += m.weight.numel()
        nominal_bits += b * m.weight.numel()
    exc = excluded_fp16_bytes(model)
    return {"representation": "group-128 asymmetric packed ints + fp16 scale + uint8 zero per group", "eligible_bytes": elig,
            "excluded_bytes": exc, "total_bytes": elig + exc, "nominal_bits_per_eligible_weight": nominal_bits / n,
            "bits_per_eligible_weight_incl_metadata": 8 * elig / n}


# ----------------------------------------------------------------------------- measured latency
@torch.no_grad()
def measure_latency(model, reps: int = 5, warmup: int = 2, prefill_lengths=(512, 2048), decode_tokens: int = 64,
                    decode_context: int = 512, seed: int = 6304, device=None) -> Dict:
    """Prefill latency (batch 1) at fixed prompt lengths and 64-token greedy decode latency (fixed shapes, EOS ignored).

    Dense FP16 execution (compressed weights are stored as dense FP16 tensors). CUDA-synchronised timings.
    """
    from transformers import DynamicCache

    device = device or model.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = model.config.vocab_size
    res = {"execution": "dense FP16 HF/PyTorch SDPA (no sparse or low-bit kernels)", "reps": reps, "warmup": warmup}
    for L in prefill_lengths:
        ids = torch.randint(0, V, (1, L), generator=g).to(device)

        def f():
            model(ids, use_cache=True, past_key_values=DynamicCache())

        with peak_memory() as pm:
            t = time_fn(f, reps=reps, warmup=warmup)
        res[f"prefill_{L}"] = {**t, **pm}
    ids = torch.randint(0, V, (1, decode_context), generator=g).to(device)

    def decode():
        cache = DynamicCache()
        out = model(ids, use_cache=True, past_key_values=cache)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        cuda_sync()
        import time as _t

        t0 = _t.perf_counter()
        for _ in range(decode_tokens):
            out = model(nxt, use_cache=True, past_key_values=cache)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        cuda_sync()
        return _t.perf_counter() - t0

    for _ in range(warmup):
        decode()
    times = []
    with peak_memory() as pm:
        for _ in range(reps):
            times.append(decode())
    arr = np.array(times)
    res[f"decode_{decode_tokens}"] = {"unit": "s (decode loop only, after a 512-token prefill)", "context": decode_context,
                                      "mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "all": times,
                                      "ms_per_token": float(arr.mean() / decode_tokens * 1000), **pm}
    return res


@torch.no_grad()
def semi_structured_microbenchmark(din=8960, dout=1536, tokens=2048, reps=10, device="cuda") -> Dict:
    """Optional: 2:4 sparse-tensor-core matmul vs dense FP16 for one down_proj-shaped GEMM (Ampere+ only)."""
    if not torch.cuda.is_available():
        return {"supported": False, "reason": "no CUDA device"}
    cap = torch.cuda.get_device_capability(0)
    if cap < (8, 0):
        return {"supported": False, "reason": f"compute capability {cap} < 8.0; no 2:4 sparse tensor cores used"}
    try:
        from torch.sparse import to_sparse_semi_structured

        W = torch.randn(dout, din, device=device, dtype=torch.float16)
        mask = torch.tensor([1, 1, 0, 0], device=device, dtype=torch.bool).repeat(dout, din // 4)
        W = W * mask
        X = torch.randn(tokens, din, device=device, dtype=torch.float16)
        Ws = to_sparse_semi_structured(W)
        dense = time_fn(lambda: torch.nn.functional.linear(X, W), reps=reps, warmup=3)
        sparse = time_fn(lambda: torch.nn.functional.linear(X, Ws), reps=reps, warmup=3)
        err = float((torch.nn.functional.linear(X, W) - torch.nn.functional.linear(X, Ws)).abs().max())
        return {"supported": True, "shape": [dout, din], "tokens": tokens, "dense_s": dense, "semi_structured_s": sparse,
                "speedup": dense["mean"] / sparse["mean"], "max_abs_diff": err,
                "note": "isolated GEMM microbenchmark only; the evaluated models still run dense FP16"}
    except Exception as e:  # pragma: no cover
        return {"supported": False, "reason": repr(e)}
