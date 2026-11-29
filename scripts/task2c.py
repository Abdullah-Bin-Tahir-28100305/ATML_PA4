#!/usr/bin/env python
"""Task 2C - KV-cache memory for Qwen/Qwen2.5-1.5B-Instruct (FP16, SDPA, greedy).

Stages:
  validate  C1: split-prefill/decode equivalence, 100%-retention equivalence, eviction == masked attention,
               finite logits (on 6 fixed prompts)
  evaluate  C2-C4: FP16 reference + 5 compressed caches at the case-specific INT4 channel-K/token-V byte budget,
               all 180 prompts (resumable per prompt)
  systems   C5: packed-cache encode/decode and decode-step latency, batch 1 and 8, both context lengths
  analysis  tables, paired bootstrap CIs, breakdowns, aligned generations
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pa4.common import (Timer, append_jsonl, check_same_device, cuda_sync, data_root, environment_record, free_cuda, load_json,
                        log, peak_memory, read_jsonl, results_dir, save_json, time_fn)
from pa4 import t2_kv as K

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = results_dir("task2", "partC")
POLICIES = ["evict_sink_recent", "evict_question", "int4_tokenwise", "int4_channelK_tokenV", "hybrid_q_int2"]
import os
SMOKE = os.environ.get("PA4_SMOKE") == "1"
MAX_NEW = 16
VALIDATE_IDS = ["KV-2048-start-0-00", "KV-2048-end-8-00", "KV-4096-middle-2-00", "KV-4096-end-0-00", "KV-2048-middle-8-01", "KV-4096-start-8-01"]
ALIGNED_IDS = ["KV-4096-start-8-00", "KV-4096-middle-8-00", "KV-4096-end-8-00", "KV-2048-middle-2-00"]


def load_all():
    from pa4.hf import load_model, load_tokenizer, model_record

    tok = load_tokenizer(MODEL)
    model = load_model(MODEL)
    cfg = model.config
    shape = K.KVShape(cfg.num_hidden_layers, cfg.num_key_value_heads, getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
    cases = read_jsonl(data_root() / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
    eos = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")})
    return tok, model, shape, cases, eos, model_record(model, MODEL)


# ============================================================================ C1
def stage_validate():
    f = OUT / "c1_validation.json"
    if f.exists():
        return log("validation exists")
    tok, model, shape, cases, eos, mrec = load_all()
    by_id = {c["id"]: c for c in cases}
    recs = []
    for cid in (VALIDATE_IDS[:2] if SMOKE else VALIDATE_IDS):
        c = by_id[cid]
        P = K.build_prompt(tok, c)
        ids, Lc = P["ids"], P["Lc"]
        suffix = ids[Lc:]
        W = 64  # compare the last W context positions + every suffix position (bounded memory on 16 GB GPUs)
        n_cmp = W + len(suffix)
        with torch.no_grad():
            full = model(torch.tensor([ids], device=model.device), logits_to_keep=n_cmp).logits[0].float()
            from transformers import GenerationConfig

            gc = GenerationConfig(do_sample=False, max_new_tokens=MAX_NEW, eos_token_id=eos, pad_token_id=eos[0], repetition_penalty=1.0)
            hf = model.generate(torch.tensor([ids], device=model.device), generation_config=gc)[0, len(ids):].tolist()
        cache, lg_ctx = K.prefill(model, ids[:Lc], logits_to_keep=W)
        lg_suf = K.forward_tokens(model, K.clone_cache(cache), suffix, Lc)[0].float()
        split = torch.cat([lg_ctx[0].float(), lg_suf])
        out_split, first_split = K.greedy_generate(model, K.clone_cache(cache), suffix, Lc, MAX_NEW, eos)
        idx = torch.arange(Lc, device=model.device)
        c100 = K.cache_from_tensors([(k.index_select(2, idx), v.index_select(2, idx)) for k, v in K.cache_tensors(cache)])
        out100, first100 = K.greedy_generate(model, c100, suffix, Lc, MAX_NEW, eos)
        # eviction (sink+recent at the INT4 budget) == full forward with the evicted keys masked for post-context queries
        budget = shape.M_b(Lc, 4)
        cev, info, _ = K.apply_policy("evict_sink_recent", cache, Lc, shape, budget, None)
        lg_ev = K.forward_tokens(model, cev, suffix, Lc)[0].float()
        T = len(ids)
        allow = torch.tril(torch.ones(T, T, dtype=torch.bool, device=model.device))
        ev_mask = torch.ones(Lc, dtype=torch.bool, device=model.device)
        ev_mask[torch.as_tensor(info["retained_idx"], device=model.device)] = False
        allow[Lc:, :Lc] &= ~ev_mask[None]
        mdt = next(model.parameters()).dtype
        m4 = torch.zeros(1, 1, T, T, device=model.device, dtype=mdt).masked_fill(~allow, torch.finfo(mdt).min)
        with torch.no_grad():
            ref_mask = model(torch.tensor([ids], device=model.device), attention_mask=m4, logits_to_keep=len(suffix)).logits[0].float()
        del m4, allow
        r = {"id": cid, "L_context": Lc, "L_total": T, "compared_positions": f"last {W} context positions + all {len(suffix)} question-suffix positions",
             "split_vs_full_logits_max_abs": float((split - full).abs().max()),
             "split_vs_full_last_logits_max_abs": float((split[-1] - full[-1]).abs().max()),
             "split_vs_full_argmax_agreement": float((split.argmax(-1) == full.argmax(-1)).float().mean()),
             "greedy_hf_generate": hf, "greedy_split_path": out_split, "greedy_tokens_identical": hf[:len(out_split)] == out_split,
             "retain100_vs_split_first_logits_max_abs": float((first100 - first_split).abs().max()), "retain100_tokens_identical": out100 == out_split,
             "eviction_vs_masked_full_max_abs": float((lg_ev - ref_mask).abs().max()),
             "eviction_vs_masked_full_argmax_agreement": float((lg_ev.argmax(-1) == ref_mask.argmax(-1)).float().mean()),
             "all_logits_finite": bool(torch.isfinite(full).all() and torch.isfinite(split).all() and torch.isfinite(lg_ev).all()),
             "decoded_split": tok.decode(out_split, skip_special_tokens=True), "gold": c["code"]}
        log(cid, {k: v for k, v in r.items() if "max_abs" in k or "identical" in k})
        recs.append(r)
        del cache, cev, c100, full, split, lg_ctx, lg_suf, lg_ev, ref_mask
        free_cuda()
    save_json(f, {"model": mrec, "records": recs, "note": "FP16 numerics: small logit differences between full and split execution are expected; "
                                                          "tokens and argmax agreement are the functional check."})


# ============================================================================ C2-C4 main evaluation
def stage_evaluate():
    tok, model, shape, cases, eos, mrec = load_all()
    check_same_device(OUT)
    out_f = OUT / "per_prompt.jsonl"
    done_ids = {r["id"] for r in read_jsonl(out_f)} if out_f.exists() else set()
    save_json(OUT / "config.json", {"model": mrec, "policies": POLICIES, "max_new_tokens": MAX_NEW, "group": K.GROUP, "sink": K.N_SINK,
                                    "recent": K.N_RECENT, "pool_kernel": K.POOL_KERNEL, "index_bytes": K.INDEX_BYTES,
                                    "retention_sharing": "one position set shared across all layers and KV heads (importance summed over layers, query heads and question tokens)",
                                    "budget": "actual serialized bytes of the uniform INT4 channel-wise-K/token-wise-V pre-question context cache (case-specific)",
                                    "answer_extractor": "first regex match \\d{5} in the decoded greedy continuation (special tokens skipped)",
                                    "decode_time_quantization": "INT4 layouts quantize every newly completed 64-token block (question + generated); "
                                                                "eviction/hybrid keep question/generated tokens in FP16 (shared component)",
                                    "fixed_parameters_note": "no retention parameter was tuned; sink=8, recent=64 prescribed; pooling kernel 7 fixed a priori from SnapKV"})
    sel_dir = OUT / "selections"
    sel_dir.mkdir(exist_ok=True)
    if SMOKE:
        cases = [c for c in cases if c["id"] in ALIGNED_IDS[:1]] + cases[:2]
    for ci, c in enumerate(cases):
        if c["id"] in done_ids:
            continue
        P = K.build_prompt(tok, c)
        ids, Lc, Lq = P["ids"], P["Lc"], P["Lq"]
        suffix = ids[Lc:]
        gold = tok(c["code"], add_special_tokens=False)["input_ids"]
        ev = set(P["evidence_tokens"])
        rec = {"id": c["id"], "target_tokens": c["target_tokens"], "position": c["position"], "distractors": c["distractors"], "code": c["code"],
               "L_context": Lc, "L_question": Lq, "L_total": len(ids), "n_evidence_tokens": len(ev), "gold_tokens": gold}
        free_cuda()
        with peak_memory() as pm:
            with Timer() as t:
                cache, _ = K.prefill(model, ids[:Lc])
        rec["context_prefill_s"], rec["prefill_peak_alloc_bytes"] = t.elapsed, pm.get("peak_allocated_bytes")
        with Timer() as t:
            imp, imp_info = K.question_importance(model, cache, suffix, Lc)
        rec["question_scoring_s"] = t.elapsed
        budget = shape.M_b(Lc, 4)
        rec["budget_bytes"], rec["fp16_context_bytes"] = budget, shape.M16(Lc)
        ref_logp = None
        selections = {}
        for pol in ["fp16_full"] + POLICIES:
            free_cuda()
            with peak_memory() as pm:
                with Timer() as tc:
                    c_pol, info, after_f = K.apply_policy(pol, cache, Lc, shape, budget, imp)
                logp = K.teacher_forced_logprobs(model, K.clone_cache(c_pol), suffix, gold, Lc, after_f() if after_f else None)
                tim = {}
                out, first = K.greedy_generate(model, c_pol, suffix, Lc, MAX_NEW, eos, after_append=after_f() if after_f else None, timings=tim)
            if ref_logp is None:
                ref_logp = logp
            text = tok.decode(out, skip_special_tokens=True)
            pred = K.extract_code(text)
            gidx = torch.tensor(gold, device=logp.device)
            kls = K.kl(ref_logp, logp)
            n_new = len(out)
            shared = (Lq + n_new) * shape.fp16_token_bytes
            if pol == "fp16_full":
                live = shape.M16(Lc + Lq + n_new)
            elif pol.startswith("int4"):
                live = shape.M_b(Lc + Lq + n_new, 4)
            else:
                live = info["bytes"] + shared
            r = {"compress_s": tc.elapsed, **tim, "peak_alloc_bytes": pm.get("peak_allocated_bytes"), "bytes": info["bytes"],
                 "fraction_of_fp16_bytes": info["fraction_of_fp16_bytes"], "within_budget": info["within_budget"],
                 "fp16_positions": info["fp16_positions"], "int2_positions": info.get("int2_positions"),
                 "k_rel_sq_err": info.get("k_rel_sq_err"), "v_rel_sq_err": info.get("v_rel_sq_err"),
                 "answer_nll": float(-logp[torch.arange(len(gold)), gidx].sum()), "kl_post_prefill": float(kls[0]),
                 "kl_teacher_forced_mean": float(kls.mean()), "generated": out, "text": text, "pred": pred, "correct": int(pred == c["code"]),
                 "n_generated": n_new, "shared_decode_component_bytes": shared, "total_live_cache_bytes_end": live}
            if info.get("retained_idx") is not None:
                kept = set(int(i) for i in info["retained_idx"])
                r["evidence_retained_fraction"] = len(ev & kept) / len(ev)
                selections[pol] = np.asarray(info["retained_idx"], dtype=np.int32)
            rec[pol] = r
            del c_pol
        np.savez_compressed(sel_dir / f"{c['id']}.npz", importance=imp.float().cpu().numpy(), evidence=np.array(sorted(ev)), **selections)
        append_jsonl(out_f, rec)
        log(f"[{ci + 1}/180] {c['id']} Lc={Lc} " + " ".join(f"{p[:10]}={rec[p]['correct']}" for p in ["fp16_full"] + POLICIES))
        del cache, imp
    log("evaluation complete")


# ============================================================================ C5 systems benchmark
def stage_systems():
    f = OUT / "c5_systems.json"
    if f.exists():
        return log("systems exists")
    tok, model, shape, cases, eos, mrec = load_all()
    check_same_device(OUT)
    rows = []
    for target in (2048, 4096):
        c = next(x for x in cases if x["target_tokens"] == target)
        P = K.build_prompt(tok, c)
        Lc = P["Lc"]
        base_cache, _ = K.prefill(model, P["ids"][:Lc])
        base = K.cache_tensors(base_cache)
        for B in (1, 8):
            kv = [(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous()) for k, v in base]
            nxt = torch.full((B, 1), P["ids"][Lc], device=model.device)
            pos = torch.full((B, 1), Lc, device=model.device)
            cpos = torch.tensor([Lc], device=model.device)

            def step(cache):
                with torch.no_grad():
                    return model(input_ids=nxt, position_ids=pos, cache_position=cpos, past_key_values=cache, use_cache=True).logits

            # FP16 reference decode step at the same shape
            fp16_cache = K.cache_from_tensors([(k.clone(), v.clone()) for k, v in kv])

            def ref_step():
                step(fp16_cache)
                fp16_cache.crop(Lc)

            with peak_memory() as pm:
                t_ref = time_fn(ref_step, reps=10, warmup=3)
            row_ref = {"L_context": Lc, "batch": B, "method": "fp16_reference", "decode_step_s": t_ref, "peak": pm,
                       "fp16_bytes": shape.M16(Lc) * B}
            rows.append(row_ref)
            del fp16_cache
            free_cuda()
            for name, bits, layout in (("int4_channelK_tokenV", 4, "channelK_tokenV"), ("int4_tokenwise", 4, "tokenK_tokenV"),
                                       ("int2_channelK_tokenV (hybrid low-precision store)", 2, "channelK_tokenV")):
                packed = [K.pack_layer(k, v, bits, layout) for k, v in kv]
                nbytes = K.serialized_bytes(packed)
                t_pack = time_fn(lambda: [K.pack_layer(k, v, bits, layout) for k, v in kv], reps=10, warmup=3)
                t_unpack = time_fn(lambda: [K.unpack_layer(p, bits, layout) for p in packed], reps=10, warmup=3)

                def packed_step():
                    cache = K.cache_from_tensors([K.unpack_layer(p, bits, layout) for p in packed])
                    step(cache)

                free_cuda()
                with peak_memory() as pm:
                    t_step = time_fn(packed_step, reps=10, warmup=3)
                rows.append({"L_context": Lc, "batch": B, "method": name, "serialized_bytes": nbytes,
                             "formula_bytes": shape.M_b(Lc, bits) * B, "pack_s": t_pack, "unpack_dequant_s": t_unpack,
                             "decode_step_with_unpack_s": t_step, "peak": pm,
                             "note": "unpack/dequantize all layers to FP16, then ordinary SDPA decode step"})
                log(f"C5 L={Lc} B={B} {name}: pack={t_pack['mean'] * 1e3:.2f}ms unpack={t_unpack['mean'] * 1e3:.2f}ms "
                    f"step={t_step['mean'] * 1e3:.2f}ms vs fp16 {t_ref['mean'] * 1e3:.2f}ms")
                del packed
                free_cuda()
        del base_cache, base
        free_cuda()
    save_json(f, {"model": mrec, "rows": rows, "reps": 10, "warmup": 3, "timing": "CUDA-synchronised wall clock (s)"})


def stage_analysis():
    from pa4.t2_kv_analysis import analyze_partC

    analyze_partC(OUT, POLICIES, ALIGNED_IDS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["validate", "evaluate", "systems", "analysis", "all"])
    a = ap.parse_args()
    save_json(OUT / "environment.json", environment_record())
    st = {"validate": stage_validate, "evaluate": stage_evaluate, "systems": stage_systems, "analysis": stage_analysis}
    for s in (st if a.stage == "all" else [a.stage]):
        log(f"##### task2c stage {s}")
        st[s]()
        free_cuda()
