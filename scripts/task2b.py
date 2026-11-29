#!/usr/bin/env python
"""Task 2B - MQAR: train dense / window / linear / dilated / hybrid models (3 seeds each) and evaluate.

Stages:  data  -> pre-generate deterministic training streams (supplied generator, split='train')
         train -> all runs (resumable per run); learning curves + final checkpoint + per-query test predictions
         sweep -> forward-only inference sweep T in {256,1024,4096,8192} with fixed random embeddings
         analysis -> tables, heatmaps, curves, theoretical-vs-measured resources
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pa4.common import (Timer, check_same_device, data_root, environment_record, free_cuda, load_json, log, peak_memory,
                        read_jsonl, results_dir, save_json, seed_everything, time_fn)
from pa4 import t2_mqar as Mq

OUT = results_dir("task2", "partB")
SEEDS = [6304, 6305, 6306]
UPDATES, BATCH, PEAK_LR, WD, WARMUP, FINAL_FRAC, CLIP = 4500, 32, 8e-4, 0.01, 200, 0.15, 1.0
EVAL_AT = [500, 1000, 1500, 2000, 3000, 4500]
if os.environ.get("PA4_SMOKE") == "1":
    UPDATES, EVAL_AT, SEEDS = 40, [20, 40], [6304]

# (run name, operator, K, training regime, part)
RUNS = [("dense_K4_mixed", "dense", 4, "mixed", "B1"), ("dense_K8_mixed", "dense", 8, "mixed", "B1"),
        ("dense_K16_mixed", "dense", 16, "mixed", "B1"), ("dense_K16_near", "dense", 16, "near", "B1"),
        ("window64_K4_near", "window64", 4, "near", "B1"), ("window64_K8_near", "window64", 8, "near", "B1"),
        ("window64_K16_near", "window64", 16, "near", "B1"), ("window64_K16_mixed", "window64", 16, "mixed", "B1"),
        ("linear_K4_mixed", "linear", 4, "mixed", "B2"), ("linear_K8_mixed", "linear", 8, "mixed", "B2"),
        ("linear_K16_mixed", "linear", 16, "mixed", "B2"),
        ("dilated_K4_mixed", "dilated", 4, "mixed", "B2"), ("dilated_K16_mixed", "dilated", 16, "mixed", "B2"),
        ("hybrid_K16_mixed", "hybrid", 16, "mixed", "B3")]

B3_SPEC = {
    "intervention": "hybrid local/global memory: heads 0-1 causal softmax window W=33, heads 2-3 causal ELU+1 linear attention, in both blocks",
    "comparator": "linear_K16_mixed (all four heads ELU+1 linear attention)",
    "motivation": "window models cannot reach far pairs (receptive field 126) while linear attention keeps a fixed state for all distances but "
                  "suffers associative interference at high K; a hybrid keeps exact local retrieval plus a global compressed path",
    "prediction_stated_before_training": "At K=16 the hybrid will (i) exceed linear_K16_mixed on near queries (distance <32 reachable by exact "
                                         "softmax heads) and (ii) exceed window64_K16_mixed on far queries (distance >=128), while (iii) remaining "
                                         "below dense_K16_mixed on far queries because its global path is the same interference-limited linear state.",
    "state_matching": "persistent decode state per layer: comparator 4 heads x (32x32 + 32) fp32 = 16,896 B; hybrid 2 heads x (32x32+32) fp32 = 8,448 B "
                      "+ local K/V buffer 2 heads x 33 tokens x (32+32) x fp16 2 B = 8,448 B -> 16,896 B. Adjustment documented: window W=33 and "
                      "FP16 storage of the local K/V buffer (precision adjustment) are chosen solely to meet this equality.",
    "parameter_count": "identical to the baseline (same projections; only the operator changes)",
    "development_selection_rule": "no hyperparameter selection: W=33 fixed by the byte-equality constraint; final checkpoint at 4,500 updates "
                                  "(dev accuracy only monitored at the fixed checkpoint updates)",
    "training": "K=16, mixed regime, seeds 6304/6305/6306, same 4,500 updates and optimiser as every other run",
}


def cfg_record():
    return {"architecture": {"vocab": 256, "d_model": 128, "heads": 4, "d_head": 32, "layers": 2, "mlp": "4x GELU", "norm": "pre-LN",
                             "positions": "sinusoidal (fixed)", "head": "linear 128->256", "dtype": "fp32"},
            "optimizer": {"name": "AdamW", "peak_lr": PEAK_LR, "weight_decay": WD, "betas": [0.9, 0.999],
                          "decay_applied_to": "2-D weight matrices and embeddings (not biases / LayerNorm)"},
            "schedule": f"linear warmup {WARMUP} updates then linear decay to {FINAL_FRAC} x peak at update {UPDATES}",
            "batch": BATCH, "updates": UPDATES, "grad_clip": CLIP, "eval_updates": EVAL_AT, "seeds": SEEDS,
            "train_stream": "make_example('train', K, regime, index) for index 0..updates*batch-1; seed-specific permutation of this fixed stream",
            "accuracy": "argmax over value IDs 128-191 (label space; chance 1/64); full-vocabulary argmax also saved",
            "runs": RUNS, "B3": B3_SPEC}


# ----------------------------------------------------------------------------- data
_GEN = None


def _init(dr):
    global _GEN
    _GEN = Mq.load_generator(Path(dr))


def _make(args):
    k, regime, idx = args
    return _GEN.make_example("train", k, regime, idx)


def train_stream(K, regime):
    f = OUT / "train_cache" / f"K{K}_{regime}_{UPDATES * BATCH}.npz"
    if f.exists():
        return dict(np.load(f))
    f.parent.mkdir(parents=True, exist_ok=True)
    n = UPDATES * BATCH
    with Timer(sync=False) as t:
        with Pool(max(1, os.cpu_count() or 1), initializer=_init, initargs=(str(data_root()),)) as p:
            exs = p.map(_make, [(K, regime, i) for i in range(n)], chunksize=512)
    arr = Mq.examples_to_arrays(exs)
    np.savez_compressed(f, **arr)
    log(f"generated train stream K={K} {regime}: {n} examples in {t.elapsed:.1f}s")
    return arr


def eval_sets():
    dr = data_root() / "data" / "mqar"
    sets = {}
    for split in ("development", "test"):
        exs = read_jsonl(dr / f"mqar_{split}.jsonl.gz")
        arr = Mq.examples_to_arrays(exs)
        valid = arr["qpos"] >= 0
        regs = np.array([e["regime"] for e in exs])
        arr["regime_per_query"] = np.repeat(regs, valid.sum(1))
        arr["ids"] = np.array([e["id"] for e in exs])
        sets[split] = arr
    return sets


def verify_generator():
    gen = Mq.load_generator(data_root())
    exs = read_jsonl(data_root() / "data" / "mqar" / "mqar_test.jsonl.gz")
    n_checked = 0
    for e in exs[::16]:
        gen.validate(e)
        idx = int(e["id"].rsplit("-", 1)[1])
        assert e == gen.make_example("test", e["K"], e["regime"], idx)
        n_checked += 1
    far = [d for e in exs if e["regime"] == "far" for d in e["distances"]]
    near = [d for e in exs if e["regime"] == "near" for d in e["distances"]]
    rec = {"frozen_test_rows_regenerated_and_validated": n_checked, "far_min": min(far), "far_max": max(far),
           "far_fraction_not_div4": float(np.mean([d % 4 != 0 for d in far])), "far_fraction_exactly_128": float(np.mean([d == 128 for d in far])),
           "near_max": max(near), "queries_per_regime": {r: sum(e["K"] for e in exs if e["regime"] == r) for r in ("near", "far", "mixed")}}
    assert rec["far_min"] >= 128 and rec["far_max"] <= 250 and rec["near_max"] < 64
    return rec


# ----------------------------------------------------------------------------- training
def lr_at(step):
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    frac = (step - WARMUP) / max(1, UPDATES - WARMUP)
    return PEAK_LR * (1 - (1 - FINAL_FRAC) * frac)


def train_run(name, op, K, regime, seed, sets, device):
    rdir = OUT / "runs" / f"{name}_s{seed}"
    if (rdir / "final.json").exists():
        return load_json(rdir / "final.json")
    rdir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = Mq.MQARModel(op).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0.0}], lr=PEAK_LR)
    data = train_stream(K, regime)
    perm = np.random.default_rng(seed).permutation(UPDATES * BATCH)
    curve, dev_curve = [], []
    model.train()
    t_train = 0.0
    for step in range(UPDATES):
        idx = perm[step * BATCH:(step + 1) * BATCH]
        t = torch.as_tensor(data["tokens"][idx], device=device).long()
        q = torch.as_tensor(data["qpos"][idx], device=device).long()
        a = torch.as_tensor(data["ans"][idx], device=device).long()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with Timer() as tm:
            loss, sel, valid = Mq.batch_loss_and_logits(model, t, q, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
        t_train += tm.elapsed
        if step % 25 == 0 or step == UPDATES - 1:
            acc = float((sel[:, Mq.VALUE_LO:Mq.VALUE_HI].argmax(-1) + Mq.VALUE_LO == a[valid]).float().mean())
            curve.append({"update": step + 1, "loss": float(loss), "train_batch_acc": acc, "lr": lr_at(step), "grad_norm": float(gn)})
            if not math.isfinite(float(loss)):
                log(f"  {name} s{seed}: non-finite loss at {step}")
        if step + 1 in EVAL_AT:
            ev = Mq.evaluate(model, sets["development"], device)
            sm = Mq.summarize_eval(ev, sets["development"]["regime_per_query"])
            dev_curve.append({"update": step + 1, "dev": sm, "dev_overall_acc": float(ev["correct_value_space"].mean())})
            log(f"  {name} s{seed} update {step + 1}: loss={float(loss):.3f} dev_acc={dev_curve[-1]['dev_overall_acc']:.3f}")
    torch.save(model.state_dict(), rdir / "final_model.pt")
    with peak_memory() as pm:
        ev = Mq.evaluate(model, sets["test"], device)
    test = Mq.summarize_eval(ev, sets["test"]["regime_per_query"])
    np.savez_compressed(rdir / "test_per_query.npz", correct=ev["correct_value_space"], correct_full=ev["correct_full_vocab"],
                        loss=ev["loss"], distance=ev["distance"], K=ev["K"], seq_index=ev["seq_index"])
    res = {"run": name, "op": op, "K_train": K, "regime_train": regime, "seed": seed, "n_params": Mq.n_params(model),
           "train_curve": curve, "dev_curve": dev_curve, "test": test, "train_time_s": t_train,
           "train_ms_per_update": 1000 * t_train / UPDATES, "eval_peak_mem": pm}
    if op == "dense":  # isolation control: impose W=64 mask at test time only
        ev2 = Mq.evaluate(model, sets["test"], device, op="window64")
        res["test_with_window64_mask_at_test_only"] = Mq.summarize_eval(ev2, sets["test"]["regime_per_query"])
        np.savez_compressed(rdir / "test_per_query_testmask_w64.npz", correct=ev2["correct_value_space"], distance=ev2["distance"], K=ev2["K"])
    from pa4.common import save_json as sj

    sj(rdir / "final.json", res)
    return res


# ----------------------------------------------------------------------------- inference sweep
def inference_sweep(device):
    rows = []
    check_same_device(OUT)
    Bs = 4
    for T in (256, 1024, 4096, 8192):
        g = torch.Generator(device="cpu").manual_seed(6304 + T)
        q, k, v = [torch.randn(Bs, Mq.N_HEADS, T, Mq.D_HEAD, generator=g).to(device) for _ in range(3)]
        emb = torch.randn(Bs, T, Mq.D_MODEL, generator=g).to(device)
        for op in ("dense", "window64", "dilated", "linear", "hybrid"):
            r = {"T": T, "op": op, "B": Bs, "H": Mq.N_HEADS, "d": Mq.D_HEAD, "dtype": "fp32",
                 "implementation": {"dense": "SDPA is_causal", "window64": "SDPA + materialised dense TxT boolean mask",
                                    "dilated": "SDPA + materialised dense HxTxT boolean mask", "linear": "chunked recurrence (chunk 64), no TxT / prefix tensors",
                                    "hybrid": "SDPA + dense TxT mask (2 heads) + chunked linear (2 heads)"}[op]}
            try:
                Mq._mask_cache.clear()
                free_cuda()
                with torch.no_grad():
                    with peak_memory() as pm:
                        t = time_fn(lambda: Mq.attention_op(op, q, k, v), reps=10, warmup=3)
                r["operator"] = {**t, **pm}
                m = Mq.MQARModel(op).to(device).eval()
                with torch.no_grad():
                    with peak_memory() as pm2:
                        t2 = time_fn(lambda: m(embeds=emb), reps=10, warmup=3)
                r["full_model_forward"] = {**t2, **pm2}
                r["status"] = "ok"
                del m
            except Exception as e:
                r["status"] = "OOM" if "out of memory" in str(e).lower() else f"error: {e}"
            rows.append(r)
            log(f"sweep T={T} {op}: {r['status']}")
    save_json(OUT / "inference_sweep.json", rows)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["data", "train", "sweep", "analysis", "all"])
    ap.add_argument("--only", default=None, help="comma-separated run-name prefixes to train (default: all)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_json(OUT / "config.json", cfg_record())
    save_json(OUT / "environment.json", environment_record())
    save_json(OUT / "theoretical_costs.json", Mq.theoretical_costs())
    if a.stage in ("data", "all", "train"):
        if not (OUT / "generator_checks.json").exists():
            save_json(OUT / "generator_checks.json", verify_generator())
        for K, reg in sorted({(r[2], r[3]) for r in RUNS}):
            train_stream(K, reg)
    if a.stage in ("train", "all"):
        check_same_device(OUT)
        sets = eval_sets()
        for name, op, K, reg, part in RUNS:
            if a.only and not any(name.startswith(p) for p in a.only.split(",")):
                continue
            for s in SEEDS:
                log(f"run {name} seed {s}")
                train_run(name, op, K, reg, s, sets, device)
                free_cuda()
    if a.stage in ("sweep", "all"):
        inference_sweep(device)
    if a.stage in ("analysis", "all"):
        from pa4.t2_analysis import analyze_partB

        analyze_partB(OUT, RUNS, SEEDS)
