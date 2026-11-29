#!/usr/bin/env python
"""Task 1 - pruning and weight quantization of Qwen/Qwen2.5-1.5B (base).

Stages (each resumable; outputs under $PA4_RESULTS/task1):
  baseline        FP16 reference: enumeration/tied-weight tests, both PPL suites, 2,000 HellaSwag, storage, latency
  probe           dense sensitivity probe on the 128 calibration sequences (no test data touched)
  prune_uniform   P1 magnitude & P2 Wanda at s in {0.25,0.5,0.75} + 2:4 Wanda diagnostic
  p3_select       P3 candidate allocations evaluated ONLY on the 32-sequence C4 development set -> selection file
  p3_final        selected P3 allocations at 50% / 75% evaluated on the held-out suites
  quant_uniform   Q1 RTN and Q2 AWQ-style at b in {8,4,3}
  q3_select       Q3 candidate bit allocations (byte budgets of Q2-INT4 / Q2-INT3) selected on the dev set
  q3_final        selected Q3 allocations evaluated on the held-out suites
  analysis        summary tables, paired bootstrap CIs, figures, qualitative cases
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pa4.common import (SEED, Timer, check_same_device, done, environment_record, free_cuda, load_json, log, results_dir,
                        save_json, seed_everything)

MODEL = "Qwen/Qwen2.5-1.5B"
OUT = results_dir("task1")
COND = results_dir("task1", "conditions")
SPARSITIES = [0.25, 0.50, 0.75]
BITS = [8, 4, 3]
# Fixed BEFORE any held-out evaluation (also written to config.json):
P3_CANDIDATES = [("uniform", 0.0)] + [("owl_block", l) for l in (0.04, 0.08, 0.12, 0.16)] + \
                [("wanda_err_proj", l) for l in (0.04, 0.08, 0.12, 0.16)]
Q3_VARIANTS = ["rel", "abs", "rel_params"]
SELECTION_RULE = "lowest perplexity on the 32-sequence C4 training development manifest (adaptive candidates only; uniform reported as reference)"
FULL_HS = {"fp16", "P1_magnitude_s50", "P2_wanda_s50", "P3_s50", "Q1_b4", "Q1_b3", "Q2_b4", "Q2_b3", "Q3_int4budget", "Q3_int3budget"}


def config_record():
    return {"model": MODEL, "seed": SEED, "sparsities": SPARSITIES, "bits": BITS, "group_size": 128,
            "p3_candidates": P3_CANDIDATES, "p3_clip": [0.10, 0.85], "p3_owl_M": 5, "q3_variants": Q3_VARIANTS,
            "q3_allowed_bits": [2, 3, 4, 8], "awq_alpha_grid": [i / 20 for i in range(20)], "selection_rule": SELECTION_RULE,
            "calibration": "128 x 512 C4 train (supplied manifest)", "development": "32 x 512 C4 train (supplied manifest)",
            "pruning_propagation": "compressed (Wanda reference)", "quant_propagation": "dense/full-precision (AWQ reference)",
            "hellaswag_full_conditions": sorted(FULL_HS), "hellaswag_diag_subset": "first 512 of the 2,000 supplied IDs"}


class Ctx:
    """Loads the model, data and evaluation requests once per process."""

    def __init__(self, need_eval=True):
        from pa4.hf import load_model, load_tokenizer, model_record
        from pa4 import t1_eval as E

        seed_everything(SEED)
        self.E = E
        self.tok = load_tokenizer(MODEL)
        self.model = load_model(MODEL)
        self.model_rec = model_record(self.model, MODEL)
        from pa4.t1_compress import Pristine

        self.pristine = Pristine(self.model)
        self.calib = E.load_calibration("calibration")
        self.dev = E.load_calibration("development")
        if need_eval:
            self.windows = {s: E.load_windows(s) for s in ("wikitext2", "c4val")}
            self.hs = E.load_hellaswag()
            self.hs_req = E.build_hellaswag_requests(self.tok, self.hs)

    def restore(self):
        self.pristine.restore(self.model)

    def dev_ppl(self):
        return self.E.eval_calibration_nll(self.model, self.dev)["ppl"]

    def evaluate(self, name: str):
        E = self.E
        res = {}
        with Timer() as t:
            for s, w in self.windows.items():
                res[s] = E.eval_ppl(self.model, w)
                log(f"  {name} {s}: ppl={res[s]['ppl']:.4f} N={res[s]['N_scored_tokens']}")
            full = name in FULL_HS
            ex = self.hs if full else self.hs[:512]
            req = self.hs_req if full else [r for r in self.hs_req if r["order"] < 512]
            res["hellaswag"] = E.eval_hellaswag(self.model, req, ex)
            res["hellaswag"]["subset"] = "full_2000" if full else "diagnostic_first_512"
            log(f"  {name} hellaswag({res['hellaswag']['subset']}): acc={res['hellaswag']['acc']:.4f} acc_norm={res['hellaswag']['acc_norm']:.4f}")
            res["calibration_nll"] = E.eval_calibration_nll(self.model, self.calib)
            res["dev_ppl"] = self.dev_ppl()
        res["eval_time_s"] = t.elapsed
        return res


def resources(ctx, kind, extra=None):
    from pa4 import t1_resources as R

    check_same_device(OUT)
    ws = R.weight_statistics(ctx.model)
    rec = {"weight_stats": {k: v for k, v in ws.items() if k != "per_unit_zeros"},
           "storage_dense_fp16": R.storage_dense_fp16(ctx.model)}
    if kind == "prune":
        rec["storage_sparse_bitmask_fp16"] = R.storage_sparse_bitmask_fp16(ctx.model, ws)
    if kind == "quant":
        rec["storage_quantized"] = R.storage_quantized(ctx.model, extra["bits"], extra["packed"])
    rec["latency"] = R.measure_latency(ctx.model)
    return rec, ws


def run_condition(ctx, name, builder, kind, meta):
    f = COND / f"{name}.json"
    if done(f):
        log(f"skip {name} (exists)")
        return load_json(f)
    log(f"=== {name}")
    ctx.restore()
    free_cuda()
    with Timer() as t:
        report = builder()
    extra = None
    if kind == "quant":
        pu = report["per_unit"]
        extra = {"bits": {u: r["bits"] for u, r in pu.items()}, "packed": {u: r["packed_bytes"] for u, r in pu.items()}}
    res_rec, ws = resources(ctx, kind, extra)
    ev = ctx.evaluate(name)
    out = {"name": name, "kind": kind, "meta": meta, "compression_time_s": t.elapsed, "compression_report": report,
           "resources": res_rec, "per_unit_zeros": ws["per_unit_zeros"], "eval": ev, "model": ctx.model_rec}
    save_json(f, out)
    return out


# ============================================================================ stages
def stage_baseline():
    f = COND / "fp16.json"
    if done(f):
        return log("baseline exists")
    from pa4.t1_compress import eligible_linears, parameter_accounting

    ctx = Ctx()
    save_json(OUT / "config.json", config_record())
    save_json(OUT / "environment.json", environment_record())
    # ---- tests: eligible matrices and tied weights
    el = eligible_linears(ctx.model)
    acc = parameter_accounting(ctx.model)
    L = ctx.model.config.num_hidden_layers
    tests = {"n_eligible_matrices": len(el), "expected": 7 * L, "pass_count": len(el) == 7 * L,
             "names_unique": len({(i, n) for i, n, _ in el}) == len(el),
             "tied_lm_head_embedding": acc["tied_lm_head_embedding"],
             "embedding_not_eligible": all(m.weight.data_ptr() != ctx.model.model.embed_tokens.weight.data_ptr() for _, _, m in el),
             "parameter_accounting": acc,
             "biases_excluded": [n for i, n, m in el if m.bias is not None and i == 0]}
    assert tests["pass_count"] and tests["names_unique"] and tests["embedding_not_eligible"]
    save_json(OUT / "baseline_tests.json", tests)
    log("enumeration tests:", {k: v for k, v in tests.items() if k != "parameter_accounting"})
    from pa4.t1_resources import semi_structured_microbenchmark

    out = run_condition(ctx, "fp16", lambda: {}, "baseline", {"description": "unchanged FP16 checkpoint"})
    save_json(OUT / "semi_structured_2of4_microbenchmark.json", semi_structured_microbenchmark())
    # fixed calibration / development identifiers
    save_json(OUT / "calibration_ids.json", {"calibration_source_rows": ctx.E.calibration_ids("calibration"),
                                             "development_source_rows": ctx.E.calibration_ids("development"),
                                             "token_window": "first 512 Qwen tokens of each selected C4 document",
                                             "hellaswag_orders_full": list(range(2000)), "hellaswag_diag_orders": list(range(512))})


def stage_probe():
    f = OUT / "sensitivity_probe.json"
    if done(f):
        return log("probe exists")
    from pa4.t1_methods import sensitivity_probe

    ctx = Ctx(need_eval=False)
    with Timer() as t:
        probe = sensitivity_probe(ctx.model, ctx.calib)
    probe["probe_time_s"] = t.elapsed
    save_json(f, probe)
    log(f"probe done in {t.elapsed:.1f}s")


def stage_prune_uniform():
    from pa4.t1_methods import prune_model

    ctx = Ctx()
    for method, tag in (("magnitude", "P1_magnitude"), ("wanda", "P2_wanda")):
        for s in SPARSITIES:
            run_condition(ctx, f"{tag}_s{int(s * 100)}", lambda m=method, s=s: prune_model(ctx.model, ctx.calib, m, uniform_sparsity=s),
                          "prune", {"method": method, "target_sparsity": s, "allocation": "uniform per-row"})
    run_condition(ctx, "P2_wanda_2of4", lambda: prune_model(ctx.model, ctx.calib, "wanda", nm=True), "prune",
                  {"method": "wanda", "target_sparsity": 0.5, "allocation": "2:4 along input channels"})


def stage_p3_select():
    from pa4.t1_methods import p3_candidate_allocation, prune_model, unit_shapes

    f = OUT / "p3_selection.json"
    if done(f):
        return log("p3 selection exists")
    probe = load_json(OUT / "sensitivity_probe.json")
    ctx = Ctx(need_eval=False)
    sizes = {u: a * b for u, (a, b) in unit_shapes(ctx.model).items()}
    cands = []
    for target in (0.5, 0.75):
        for design, lam in P3_CANDIDATES:
            alloc = p3_candidate_allocation(design, lam, target, probe, sizes)
            ctx.restore()
            with Timer() as t:
                prune_model(ctx.model, ctx.calib, "wanda", zeros_per_unit=alloc["zeros"], measure_error=False)
            dev = ctx.dev_ppl()
            z = sum(alloc["zeros"].values())
            rec = {"target": target, "design": design, "lambda": lam, "dev_ppl": dev, "zeros": z,
                   "achieved_sparsity": z / sum(sizes.values()), "s_min": min(alloc["s_final"].values()),
                   "s_max": max(alloc["s_final"].values()), "prune_time_s": t.elapsed}
            log(f"  P3 cand target={target} {design} lam={lam}: dev_ppl={dev:.4f}")
            cands.append(rec)
            save_json(OUT / "p3_candidates_partial.json", cands)
    sel = {}
    for target in (0.5, 0.75):
        ad = [c for c in cands if c["target"] == target and c["design"] != "uniform"]
        best = min(ad, key=lambda c: c["dev_ppl"])
        uni = [c for c in cands if c["target"] == target and c["design"] == "uniform"][0]
        sel[str(target)] = {"design": best["design"], "lambda": best["lambda"], "dev_ppl": best["dev_ppl"], "uniform_dev_ppl": uni["dev_ppl"]}
    save_json(f, {"rule": SELECTION_RULE, "selected": sel, "candidates": cands,
                  "selected_before_test_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "note": "No WikiText-2 / C4-validation / HellaSwag data were loaded in this stage."})
    log("P3 selection:", sel)


def stage_p3_final():
    from pa4.t1_methods import p3_candidate_allocation, prune_model, unit_shapes

    sel = load_json(OUT / "p3_selection.json")["selected"]
    probe = load_json(OUT / "sensitivity_probe.json")
    ctx = Ctx()
    sizes = {u: a * b for u, (a, b) in unit_shapes(ctx.model).items()}
    for target in (0.5, 0.75):
        s = sel[str(target)]
        alloc = p3_candidate_allocation(s["design"], s["lambda"], target, probe, sizes)
        save_json(OUT / f"p3_allocation_s{int(target * 100)}.json", alloc)
        run_condition(ctx, f"P3_s{int(target * 100)}",
                      lambda a=alloc: prune_model(ctx.model, ctx.calib, "wanda", zeros_per_unit=a["zeros"]), "prune",
                      {"method": "wanda", "target_sparsity": target, "allocation": f"{s['design']} lambda={s['lambda']}",
                       "unit": alloc["unit"]})


def _bits_uniform(ctx, b):
    from pa4.t1_methods import unit_shapes

    return {u: b for u in unit_shapes(ctx.model)}


def stage_quant_uniform():
    from pa4.t1_methods import quantize_model

    ctx = Ctx()
    for b in BITS:
        run_condition(ctx, f"Q1_b{b}", lambda b=b: quantize_model(ctx.model, ctx.calib, _bits_uniform(ctx, b), awq=False),
                      "quant", {"method": "RTN group-128 asymmetric", "bits": b})
    for b in BITS:
        run_condition(ctx, f"Q2_b{b}", lambda b=b: quantize_model(ctx.model, ctx.calib, _bits_uniform(ctx, b), awq=True,
                                                                  fp_check_layers=(0, 13, 27)),
                      "quant", {"method": "AWQ-style scale search + same quantizer", "bits": b})


def stage_q3_select():
    from pa4.t1_compress import packed_tensor_bytes
    from pa4.t1_methods import q3_candidate_allocation, quantize_model, unit_shapes

    f = OUT / "q3_selection.json"
    if done(f):
        return log("q3 selection exists")
    probe = load_json(OUT / "sensitivity_probe.json")
    ctx = Ctx(need_eval=False)
    shapes = unit_shapes(ctx.model)
    sizes = {u: a * b for u, (a, b) in shapes.items()}
    cands = []
    for budget_bits in (4, 3):
        budget = sum(packed_tensor_bytes(*shapes[u], budget_bits) for u in shapes)
        ctx.restore()
        quantize_model(ctx.model, ctx.calib, _bits_uniform(ctx, budget_bits), awq=True)
        cands.append({"budget": f"int{budget_bits}", "variant": "uniform(Q2)", "dev_ppl": ctx.dev_ppl(), "eligible_packed_bytes": budget})
        for v in Q3_VARIANTS:
            alloc = q3_candidate_allocation(v, budget, probe, sizes)
            ctx.restore()
            quantize_model(ctx.model, ctx.calib, alloc["bits"], awq=True)
            dev = ctx.dev_ppl()
            cands.append({"budget": f"int{budget_bits}", "variant": v, "dev_ppl": dev, "eligible_packed_bytes": alloc["eligible_packed_bytes"],
                          "budget_eligible_bytes": budget, "avg_bits": alloc["avg_bits"],
                          "bit_histogram": {str(b): sum(1 for x in alloc["bits"].values() if x == b) for b in (2, 3, 4, 8)}})
            log(f"  Q3 cand int{budget_bits} {v}: dev_ppl={dev:.4f} avg_bits={alloc['avg_bits']:.3f}")
            save_json(OUT / "q3_candidates_partial.json", cands)
    sel = {}
    for bb in ("int4", "int3"):
        ad = [c for c in cands if c["budget"] == bb and c["variant"] != "uniform(Q2)"]
        best = min(ad, key=lambda c: c["dev_ppl"])
        sel[bb] = {"variant": best["variant"], "dev_ppl": best["dev_ppl"],
                   "uniform_dev_ppl": [c for c in cands if c["budget"] == bb and c["variant"] == "uniform(Q2)"][0]["dev_ppl"]}
    save_json(f, {"rule": SELECTION_RULE, "selected": sel, "candidates": cands,
                  "selected_before_test_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log("Q3 selection:", sel)


def stage_q3_final():
    from pa4.t1_compress import packed_tensor_bytes
    from pa4.t1_methods import q3_candidate_allocation, quantize_model, unit_shapes

    sel = load_json(OUT / "q3_selection.json")["selected"]
    probe = load_json(OUT / "sensitivity_probe.json")
    ctx = Ctx()
    shapes = unit_shapes(ctx.model)
    sizes = {u: a * b for u, (a, b) in shapes.items()}
    for bb, budget_bits in (("int4", 4), ("int3", 3)):
        budget = sum(packed_tensor_bytes(*shapes[u], budget_bits) for u in shapes)
        alloc = q3_candidate_allocation(sel[bb]["variant"], budget, probe, sizes)
        assert alloc["eligible_packed_bytes"] <= budget
        save_json(OUT / f"q3_allocation_{bb}.json", alloc)
        run_condition(ctx, f"Q3_{bb}budget", lambda a=alloc: quantize_model(ctx.model, ctx.calib, a["bits"], awq=True), "quant",
                      {"method": "AWQ-style mixed precision", "budget": f"<= Q2 uniform {bb} packed bytes",
                       "variant": sel[bb]["variant"], "avg_bits": alloc["avg_bits"]})


def stage_analysis():
    from pa4.t1_analysis import run_analysis

    run_analysis(OUT)


STAGES = {"baseline": stage_baseline, "probe": stage_probe, "prune_uniform": stage_prune_uniform, "p3_select": stage_p3_select,
          "p3_final": stage_p3_final, "quant_uniform": stage_quant_uniform, "q3_select": stage_q3_select,
          "q3_final": stage_q3_final, "analysis": stage_analysis}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES) + ["all"])
    a = ap.parse_args()
    for name in (STAGES if a.stage == "all" else [a.stage]):
        log(f"##### task1 stage {name}")
        STAGES[name]()
        free_cuda()
