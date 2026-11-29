#!/usr/bin/env python
"""Task 2A - exact attention operators: correctness, causality, edge cases, latency and memory.

B=2, H=4, d_h=64, L in {256,...,8192}, FP16 and FP32. Ten warmed-up CUDA-synchronised repetitions per condition.
Outputs: $PA4_RESULTS/task2/partA/{correctness.json, benchmark.jsonl, summary.csv, figures/}
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pa4.common import (append_jsonl, check_same_device, environment_record, free_cuda, log, peak_memory, read_jsonl,
                        results_dir, save_json, time_fn)
from pa4.t2_attention import (dense_attention, sdpa, sdpa_default_choice, tiled_attention, tiled_attention_recompute)

OUT = results_dir("task2", "partA")
B, H, D = 2, 4, 64
LENGTHS = [256, 512, 1024, 2048, 4096, 8192]
DTYPES = {"fp16": torch.float16, "fp32": torch.float32}
METHODS = ["dense", "tiled_autograd", "tiled_recompute", "sdpa_default", "sdpa_flash", "sdpa_efficient", "sdpa_math", "sdpa_cudnn"]
REPS, WARMUP = 10, 3
import os
if os.environ.get("PA4_SMOKE") == "1":  # offline CPU smoke test only
    LENGTHS, REPS, WARMUP = [64, 192], 2, 1


def make_inputs(L, dtype, dev, seed=6304):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v, do = [torch.randn(B, H, L, D, generator=g).to(dev, dtype) for _ in range(4)]
    return q, k, v, do


def fn_for(method, block=128):
    return {"dense": lambda q, k, v: dense_attention(q, k, v),
            "tiled_autograd": lambda q, k, v: tiled_attention(q, k, v, block, block),
            "tiled_recompute": lambda q, k, v: tiled_attention_recompute(q, k, v, block, block),
            "sdpa_default": lambda q, k, v: sdpa(q, k, v, None),
            "sdpa_flash": lambda q, k, v: sdpa(q, k, v, "flash"),
            "sdpa_efficient": lambda q, k, v: sdpa(q, k, v, "efficient"),
            "sdpa_math": lambda q, k, v: sdpa(q, k, v, "math"),
            "sdpa_cudnn": lambda q, k, v: sdpa(q, k, v, "cudnn")}[method]


def fwd_bwd(f, q, k, v, do):
    q.grad = k.grad = v.grad = None
    o = f(q, k, v)
    o.backward(do)
    return o


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


# ----------------------------------------------------------------------------- correctness
def correctness(dev):
    rec = {"tile_sweep": [], "vs_fp32_reference": [], "causality": [], "edge_cases": []}
    # tile sizes x dtypes (including a non-multiple length)
    for L in (256, 1000):
        for dn, dt in DTYPES.items():
            q, k, v, do = make_inputs(L, dt, dev)
            ref = dense_attention(q.double(), k.double(), v.double())
            for b in (32, 64, 128, 256):
                o = tiled_attention_recompute(q, k, v, b, b)
                rec["tile_sweep"].append({"L": L, "dtype": dn, "block": b, "max_abs_err_vs_fp64": float((o.double() - ref).abs().max()),
                                          "finite": bool(torch.isfinite(o).all())})
    # output and gradient errors vs dense FP32 reference (and dense fp32 vs fp64 at small L)
    for L in LENGTHS:
        for dn, dt in DTYPES.items():
            q0, k0, v0, do0 = make_inputs(L, dt, dev)
            try:
                qr, kr, vr = [t.float().clone().requires_grad_(True) for t in (q0, k0, v0)]
                ref = fwd_bwd(lambda a, b, c: dense_attention(a, b, c), qr, kr, vr, do0.float())
                gref = [qr.grad, kr.grad, vr.grad]
            except Exception as e:
                if not is_oom(e):
                    raise
                rec["vs_fp32_reference"].append({"L": L, "dtype": dn, "status": "reference OOM (dense FP32 infeasible)"})
                free_cuda()
                continue
            if L <= 1024:
                q64, k64, v64 = [t.double().clone().requires_grad_(True) for t in (q0, k0, v0)]
                o64 = fwd_bwd(lambda a, b, c: dense_attention(a, b, c), q64, k64, v64, do0.double())
                rec["vs_fp32_reference"].append({"L": L, "dtype": "fp32_dense_vs_fp64", "method": "dense_fp32",
                                                 "out_max_abs_err": float((ref.double() - o64).abs().max()),
                                                 "grad_max_abs_err": [float((a.double() - b.grad).abs().max()) for a, b in zip(gref, (q64, k64, v64))]})
            for m in METHODS:
                q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
                try:
                    o = fwd_bwd(fn_for(m), q, k, v, do0)
                    r = {"L": L, "dtype": dn, "method": m, "status": "ok",
                         "out_max_abs_err": float((o.float() - ref).abs().max()),
                         "out_mean_abs_err": float((o.float() - ref).abs().mean()),
                         "grad_max_abs_err": {n: float((a.grad.float() - g).abs().max()) for n, a, g in zip("qkv", (q, k, v), gref)},
                         "grad_rel_fro_err": {n: float((a.grad.float() - g).norm() / g.norm()) for n, a, g in zip("qkv", (q, k, v), gref)},
                         "finite": bool(torch.isfinite(o).all())}
                except Exception as e:
                    r = {"L": L, "dtype": dn, "method": m, "status": "OOM" if is_oom(e) else f"unsupported: {type(e).__name__}: {str(e)[:160]}"}
                rec["vs_fp32_reference"].append(r)
                free_cuda()
            del ref, gref
            free_cuda()
    # causality: perturb future keys/values
    L, i0 = 512, 200
    for dn, dt in DTYPES.items():
        q, k, v, _ = make_inputs(L, dt, dev)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, i0 + 1:] += 5 * torch.randn_like(k2[:, :, i0 + 1:])
        v2[:, :, i0 + 1:] += 5 * torch.randn_like(v2[:, :, i0 + 1:])
        for m in ("dense", "tiled_recompute", "sdpa_default", "sdpa_math"):
            try:
                a = fn_for(m)(q, k, v)[:, :, :i0 + 1]
                b = fn_for(m)(q, k2, v2)[:, :, :i0 + 1]
                c = fn_for(m)(q, k2, v2)[:, :, i0 + 1:] - fn_for(m)(q, k, v)[:, :, i0 + 1:]
                rec["causality"].append({"dtype": dn, "method": m, "max_change_past_outputs": float((a - b).abs().max()),
                                         "max_change_future_outputs": float(c.abs().max())})
            except Exception as e:
                rec["causality"].append({"dtype": dn, "method": m, "status": f"unsupported: {type(e).__name__}"})
    # edge cases: extreme scores, all-masked row
    for dn, dt in DTYPES.items():
        q, k, v, _ = make_inputs(256, dt, dev)
        qx = (q.float() * (30.0 if dt == torch.float16 else 300.0)).to(dt)
        ref = dense_attention(qx.double(), k.double(), v.double())
        for m in ("dense", "tiled_recompute", "sdpa_default", "sdpa_math"):
            try:
                o = fn_for(m)(qx, k, v)
                rec["edge_cases"].append({"case": "extreme scores (q scaled)", "dtype": dn, "method": m, "finite": bool(torch.isfinite(o).all()),
                                          "max_abs_err_vs_fp64": float((o.double() - ref).nan_to_num(1e9).abs().max())})
            except Exception as e:
                rec["edge_cases"].append({"case": "extreme scores", "dtype": dn, "method": m, "status": f"unsupported: {type(e).__name__}"})
        mask = torch.ones(256, 256, dtype=torch.bool, device=dev)
        mask[10, :] = False  # query 10 may attend to nothing
        o = dense_attention(q, k, v, mask=mask)
        try:
            so = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask & torch.tril(mask))
            sdpa_row = {"finite": bool(torch.isfinite(so[:, :, 10]).all()), "abs_max": float(so[:, :, 10].float().nan_to_num(float('nan')).abs().max())}
        except Exception as e:
            sdpa_row = {"status": f"unsupported: {type(e).__name__}"}
        rec["edge_cases"].append({"case": "all-masked query row", "dtype": dn, "dense_row_output_abs_max": float(o[:, :, 10].abs().max()),
                                  "dense_convention": "fully masked rows return 0", "sdpa_boolean_mask_row": sdpa_row})
    return rec


# ----------------------------------------------------------------------------- benchmark
def benchmark(dev, out_file):
    done_keys = {(r["L"], r["dtype"], r["method"]) for r in read_jsonl(out_file)} if out_file.exists() else set()
    for L in LENGTHS:
        for dn, dt in DTYPES.items():
            q0, k0, v0, do = make_inputs(L, dt, dev)
            default_choice = sdpa_default_choice(q0, k0, v0)
            for m in METHODS:
                if (L, dn, m) in done_keys:
                    continue
                f = fn_for(m)
                r = {"L": L, "dtype": dn, "method": m, "B": B, "H": H, "d": D, "reps": REPS, "warmup": WARMUP,
                     "sdpa_default_dispatch": default_choice if m == "sdpa_default" else None,
                     "theoretical_intermediate_score_bytes": (B * H * L * L * 4 if m in ("dense", "sdpa_math") else B * H * 128 * 128 * 4 if "tiled" in m else None)}
                try:
                    with torch.no_grad():
                        with peak_memory() as pm_f:
                            tf = time_fn(lambda: f(q0, k0, v0), reps=REPS, warmup=WARMUP)
                    r["forward"] = {**tf, **pm_f}
                    free_cuda()
                    q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
                    with peak_memory() as pm_b:
                        tb = time_fn(lambda: fwd_bwd(f, q, k, v, do), reps=REPS, warmup=WARMUP)
                    r["forward_backward"] = {**tb, **pm_b}
                    r["status"] = "ok"
                except Exception as e:
                    r["status"] = "OOM" if is_oom(e) else f"unsupported: {type(e).__name__}: {str(e)[:200]}"
                log(f"L={L} {dn} {m}: {r['status']}" + (f" fwd={r['forward']['mean'] * 1e3:.2f}ms fwdbwd={r['forward_backward']['mean'] * 1e3:.2f}ms" if r["status"] == "ok" else ""))
                append_jsonl(out_file, r)
                free_cuda()


def summarize(out_file):
    rows = read_jsonl(out_file)
    flat = []
    for r in rows:
        x = {"L": r["L"], "dtype": r["dtype"], "method": r["method"], "status": r["status"], "default_dispatch": r.get("sdpa_default_dispatch")}
        if r["status"] == "ok":
            x.update({"fwd_ms": 1e3 * r["forward"]["mean"], "fwd_ms_std": 1e3 * r["forward"]["std"],
                      "fwdbwd_ms": 1e3 * r["forward_backward"]["mean"], "fwdbwd_ms_std": 1e3 * r["forward_backward"]["std"],
                      "fwd_peak_alloc_MB": r["forward"].get("peak_allocated_increment_bytes", 0) / 2**20,
                      "fwdbwd_peak_alloc_MB": r["forward_backward"].get("peak_allocated_increment_bytes", 0) / 2**20,
                      "fwdbwd_peak_reserved_MB": r["forward_backward"].get("peak_reserved_bytes", 0) / 2**20})
        flat.append(x)
    keys = sorted({k for x in flat for k in x}, key=lambda k: list(flat[0]).index(k) if k in flat[0] else 99)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        (OUT / "figures").mkdir(exist_ok=True)
        for metric, ylab in (("fwd_ms", "forward latency (ms)"), ("fwdbwd_ms", "forward+backward latency (ms)"),
                             ("fwdbwd_peak_alloc_MB", "peak allocated increment, fwd+bwd (MiB)")):
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
            for i, dn in enumerate(DTYPES):
                for m in METHODS:
                    pts = [(x["L"], x[metric]) for x in flat if x["dtype"] == dn and x["method"] == m and x["status"] == "ok"]
                    if pts:
                        ax[i].plot(*zip(*pts), "o-", label=m, ms=3)
                ax[i].set_xscale("log", base=2); ax[i].set_yscale("log"); ax[i].set_xlabel("sequence length L")
                ax[i].set_ylabel(ylab); ax[i].set_title(f"{dn}, B=2 H=4 d=64, mean of {REPS} reps")
            ax[0].legend(fontsize=6)
            fig.tight_layout(); fig.savefig(OUT / "figures" / f"{metric}.png", dpi=160); plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["correctness", "benchmark", "summary", "all"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    save_json(OUT / "environment.json", environment_record())
    if a.stage in ("correctness", "all") and not (OUT / "correctness.json").exists():
        save_json(OUT / "correctness.json", correctness(dev))
        log("correctness written")
    if a.stage in ("benchmark", "all"):
        check_same_device(OUT)
        benchmark(dev, OUT / "benchmark.jsonl")
    if a.stage in ("summary", "all", "benchmark"):
        summarize(OUT / "benchmark.jsonl")
