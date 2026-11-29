#!/usr/bin/env python
"""Task 3 - draft-model distillation for exact speculative decoding.

Stages (resumable; outputs under $PA4_RESULTS/task3):
  checks         tokenizer/chat-template agreement, split-prefill + cache-crop consistency, batched padding equivalence
  sampler_tests  100,000-sequence Markov chi-square (correct sampler + deliberately incorrect residual) incl. EOS variant
  banks          teacher + original-draft banks (course position rule) and the exact-speculative (gamma=4) bank
  teacher_pool   frozen teacher responses for the 800 training prompts (off-policy collection)
  distill        off-/on-policy LoRA distillation, seeds 6304/6305; adapter save; merge into fresh FP16 backbone
  student_banks  each trained student's own-policy prefix bank (named producing checkpoint)
  bank_metrics   forward/reverse KL, TV, greedy agreement, 1-TV on every bank for original + 4 merged drafts
  costs          isolated draft/target decode and verification costs; unmerged-adapter wrapper cost
  spec_bench     EOS-aware 120-prompt benchmark (gamma 2,4; 2 paired reps; 5 drafts; adjacent target-only) +
                 24-prompt fixed-64-token diagnostic (EOS ignored for timing only)
  standalone     standalone draft accuracy (512 math / 32 short caps; temperature 1; 2 paired reps)
  analysis       tables, bootstrap CIs, cost model, figures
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

from pa4.common import (SEED, Timer, append_jsonl, check_same_device, ckpt_dir, environment_record, free_cuda, load_json, log,
                        read_jsonl, results_dir, save_json, stable_int, write_jsonl)
from pa4 import t3_distill as Dl
from pa4 import t3_eval as Ev
from pa4 import t3_spec as S

TARGET, DRAFT = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
OUT = results_dir("task3")
SEEDS = [6304, 6305]
METHODS = ["off_policy", "on_policy"]
GAMMAS = [2, 4]
REPS = [0, 1]
SMOKE = os.environ.get("PA4_SMOKE") == "1"
N_DIAG = 24


def students():
    return [f"{m}_s{s}" for s in SEEDS for m in METHODS]


def merged_path(name):
    return ckpt_dir("task3_merged", name)


def load_tok():
    from pa4.hf import load_tokenizer

    return load_tokenizer(TARGET)


def load(name):
    from pa4.hf import load_model

    return load_model(name if name in (TARGET, DRAFT) else str(merged_path(name)))


def load_draft(dname):
    return load(DRAFT) if dname == "original" else load(dname)


def prompts():
    p = Dl.test_prompts()
    return p[:4] + p[60:63] if SMOKE else p


# ============================================================================ checks
def stage_checks():
    f = OUT / "checks.json"
    if f.exists():
        return log("checks exist")
    from pa4.hf import load_tokenizer

    tt, td = load_tokenizer(TARGET), load_tokenizer(DRAFT)
    fixed = ["What is 17 * 23?", "Read this report date: May 25, 2020. Return only the month.", "Unicode: π ≈ 3.14159 — ok?", "Hello there"]
    tok_rec = [{"prompt": s, "chat_ids_equal": tt.apply_chat_template([{"role": "user", "content": s}], tokenize=True, add_generation_prompt=True) ==
                td.apply_chat_template([{"role": "user", "content": s}], tokenize=True, add_generation_prompt=True),
                "plain_ids_equal": tt.encode(s) == td.encode(s),
                "chat_text": tt.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)} for s in fixed]
    assert all(r["chat_ids_equal"] for r in tok_rec), "target/draft chat-template ids differ"
    rec = {"tokenizer_agreement": tok_rec, "eos_ids": Dl.eos_ids(tt), "format": "Qwen2.5 chat template, default system prompt, add_generation_prompt=True (non-thinking)"}
    for name in (TARGET, DRAFT):
        m = load(name)
        ids = Dl.chat_ids(tt, "Natalia sold clips to 48 of her friends in April. How many clips did she sell?") + \
            tt.encode("She sold 48 clips in April and half as many in May, so 48 + 24 = 72 clips in total.")
        with torch.no_grad():
            full = torch.softmax(m(torch.tensor([ids], device=m.device)).logits[0].float(), -1)
        st = S.HFState(m)
        st.prefill(ids[:20])
        part = [st.extend(ids[20:35]), st.extend(ids[35:])]
        split = torch.cat(part)
        st.crop(30)
        re_ = st.extend(ids[30:])
        # extend(ids[a:b]) returns the next-token distribution after each appended token, i.e. full[a:b]
        rec[name] = {"split_prefill_max_abs_prob_diff": float((split - full[20:]).abs().max()),
                     "crop_reextend_max_abs_prob_diff": float((re_ - full[30:]).abs().max()),
                     "argmax_agreement": float((split.argmax(-1) == full[20:].argmax(-1)).float().mean())}
        # padding equivalence of the batched sampler (greedy): padded rows == unpadded single rows
        pr = [Dl.chat_ids(tt, "Hi"), Dl.chat_ids(tt, "Explain the rule of three in one sentence please.")]
        b = Dl.batched_sample(m, pr, [12, 12], Dl.eos_ids(tt), 0, greedy=True, pad_id=tt.pad_token_id or 0)
        single = [Dl.batched_sample(m, [p], [12], Dl.eos_ids(tt), 0, greedy=True, pad_id=tt.pad_token_id or 0)[0] for p in pr]
        rec[name]["batched_left_padding_greedy_equal"] = [x["tokens"] == y["tokens"] for x, y in zip(b, single)]
        log(name, rec[name])
        del m
        free_cuda()
    save_json(f, rec)


# ============================================================================ sampler tests
def stage_sampler_tests():
    f = OUT / "sampler_tests.json"
    if f.exists():
        return log("sampler tests exist")
    P = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]])
    Q = torch.tensor([[0.2, 0.2, 0.6], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2]])
    N = 20000 if SMOKE else 100000
    rec = {"target_transition": P.tolist(), "draft_transition": Q.tolist(), "initial_context_token": 0, "length": 3, "n": N, "seed": SEED}
    for label, gamma, mode, eos in (("correct_gamma1", 1, "correct", None), ("correct_gamma2", 2, "correct", None),
                                    ("correct_gamma4_truncated", 4, "correct", None), ("incorrect_residual_p_gamma2", 2, "p", None),
                                    ("correct_gamma2_eos2", 2, "correct", 2), ("incorrect_residual_p_gamma2_eos2", 2, "p", 2)):
        g = torch.Generator().manual_seed(SEED)
        samples, stats = [], {"rounds": 0, "accepted": 0, "proposed": 0, "bonus": 0, "residual": 0, "one_token_rounds": 0, "fully_accepted_rounds": 0}
        with Timer(sync=False) as t:
            for _ in range(N):
                st = S.speculative_generate(S.MarkovState(P), S.MarkovState(Q), [0], gamma, 3, [eos] if eos is not None else [], g, residual_mode=mode)
                samples.append(tuple(st.tokens))
                stats["rounds"] += st.rounds; stats["accepted"] += st.accepted; stats["proposed"] += st.proposed
                stats["bonus"] += st.bonus_tokens; stats["residual"] += st.residual_tokens
                stats["one_token_rounds"] += st.one_token_rounds; stats["fully_accepted_rounds"] += st.fully_accepted_rounds
        r = S.chi_square_test(samples, S.markov_joint(0, P, 3, eos))
        r.update(stats=stats, gamma=gamma, residual_mode=mode, eos=eos, seconds=t.elapsed,
                 reject_at_0_01=r["p_value"] < 0.01)
        rec[label] = r
        log(f"{label}: chi2={r['chi2']:.2f} df={r['df']} p={r['p_value']:.4g} min_expected={r['min_expected']:.1f}")
    assert not rec["correct_gamma2"]["reject_at_0_01"] and rec["incorrect_residual_p_gamma2"]["reject_at_0_01"]
    save_json(f, rec)


# ============================================================================ banks
def stage_banks():
    f = OUT / "banks" / "common_banks.jsonl.gz"
    if f.exists():
        return log("common banks exist")
    tok = load_tok()
    ps = prompts()
    recs, seqs, times = [], {}, {}
    for which, name, seed in (("teacher", TARGET, 6304), ("original_draft", DRAFT, 6304 + 123)):
        m = load(name)
        with Timer() as t:
            r, s = Ev.generate_bank_standalone(m, tok, ps, which, name, seed)
        times[which] = t.elapsed
        recs += r
        seqs[which] = s
        del m
        free_cuda()
    tgt, dr = load(TARGET), load(DRAFT)
    with Timer() as t:
        r, s = Ev.generate_bank_speculative(tgt, dr, tok, ps)
    times["exact_spec_original_gamma4"] = t.elapsed
    recs += r
    seqs["exact_spec_original_gamma4"] = s
    write_jsonl(f, recs)
    save_json(OUT / "banks" / "common_bank_sequences.json", {"sequences": seqs, "generation_time_s": times,
                                                             "note": "teacher/original_draft: batched temperature-1 sampling, 192-token cap; positions selected with the "
                                                                     "course rule random.Random('PA4-banks-v1:6304:<pid>:<bank>'). The course script's own "
                                                                     "--prefix-banks path fails under transformers 4.57.1 (generate() rejects generator=)."})
    log(f"banks: {len(recs)} records")


def stage_teacher_pool():
    f = OUT / "teacher_pool.json"
    if f.exists():
        return log("teacher pool exists")
    tok = load_tok()
    pool = Dl.train_pool()
    if SMOKE:
        pool = pool[:20] + pool[500:520]
    m = load(TARGET)
    eos = Dl.eos_ids(tok)
    out = {}
    with Timer() as t:
        for cat in ("math", "short"):
            items = [p for p in pool if p["category"] == cat]
            for b0 in range(0, len(items), 50):
                chunk = items[b0:b0 + 50]
                seed = stable_int("teacher_pool", cat, b0)
                res = Dl.batched_sample(m, [Dl.chat_ids(tok, p["text"]) for p in chunk], [Dl.CAP[cat]] * len(chunk), eos, seed,
                                        pad_id=tok.pad_token_id or 0)
                for p, r in zip(chunk, res):
                    out[p["id"]] = {"tokens": r["tokens"], "termination": r["termination"], "seed": seed, "category": cat}
    save_json(f, {"pool": out, "generation_time_s": t.elapsed, "n": len(out), "temperature": 1.0, "top_p": 1.0, "caps": Dl.CAP,
                  "note": "frozen collection; cycled deterministically to the token quota by the training schedule"})
    log(f"teacher pool {len(out)} responses in {t.elapsed:.1f}s")


def stage_distill():
    from peft import PeftModel

    tok = load_tok()
    pool = Dl.train_pool()
    if SMOKE:
        Dl.QUOTA.update(math=300, short=100)
        pool = pool[:20] + pool[500:520]
    tp = load_json(OUT / "teacher_pool.json")
    teacher = None
    for seed in SEEDS:
        for method in METHODS:
            name = f"{method}_s{seed}"
            rdir = OUT / "distill" / name
            if (rdir / "train_log.json").exists():
                if not (merged_path(name) / "config.json").exists():  # merged checkpoint lost (e.g. new VM): re-merge, never retrain
                    mres = Dl.merge_adapter(DRAFT, ckpt_dir("task3_adapters", name), merged_path(name))
                    append_jsonl(rdir / "remerge_log.jsonl", mres)
                    log(f"re-merged {name} in {mres['merge_s']:.1f}s")
                log(f"skip {name} (trained)")
                continue
            if teacher is None:
                teacher = load(TARGET)
            rdir.mkdir(parents=True, exist_ok=True)
            log(f"=== distill {name}")
            student = Dl.make_student(DRAFT, seed)
            counts = Dl.lora_param_counts(student)
            res = Dl.distill(method, seed, teacher, tok, student, pool, tp["pool"], log_fn=log)
            adir = ckpt_dir("task3_adapters", name)
            student.save_pretrained(str(adir))
            # merged-vs-unmerged numerical check on a fixed prompt batch
            student.eval()
            chk_prompts = [Dl.chat_ids(tok, p["text"]) for p in Dl.test_prompts()[::30]]
            unmerged_logits = []
            with torch.no_grad():
                for p in chk_prompts:
                    unmerged_logits.append(student(input_ids=torch.tensor([p], device=teacher.device)).logits[0].float())
            del student
            free_cuda()
            mres = Dl.merge_adapter(DRAFT, adir, merged_path(name))
            merged = load(name)
            diffs = []
            with torch.no_grad():
                for p, ul in zip(chk_prompts, unmerged_logits):
                    ml = merged(input_ids=torch.tensor([p], device=merged.device)).logits[0].float()
                    diffs.append({"max_abs_logit_diff": float((ml - ul).abs().max()),
                                  "argmax_agreement": float((ml.argmax(-1) == ul.argmax(-1)).float().mean())})
            del merged
            free_cuda()
            res["costs"]["merge_s"] = mres["merge_s"]
            res["costs"]["teacher_pool_generation_s_shared"] = tp["generation_time_s"] if method == "off_policy" else 0.0
            res.update(param_counts=counts, merged_vs_unmerged=diffs, adapter_dir=str(adir), merged_dir=mres["out_dir"])
            write_jsonl(rdir / "presentations.jsonl.gz", res.pop("presentations"))
            save_json(rdir / "train_log.json", res)
            log(f"{name}: updates={res['n_updates']} skipped={res['n_skipped_updates']} wall={res['total_wall_s']:.0f}s costs={res['costs']}")


def stage_student_banks():
    tok = load_tok()
    ps = prompts()
    for name in students():
        f = OUT / "banks" / f"own_{name}.jsonl.gz"
        if f.exists():
            continue
        m = load(name)
        recs, seqs = Ev.generate_bank_standalone(m, tok, ps, f"own_{name}", f"merged student {name} ({merged_path(name)})",
                                                 stable_int("own_bank", name) % (2**31))
        write_jsonl(f, recs)
        del m
        free_cuda()
        log(f"student bank {name}: {len(recs)} records")


def stage_bank_metrics():
    f = OUT / "bank_metrics.jsonl.gz"
    if f.exists():
        return log("bank metrics exist")
    tok = load_tok()
    records = read_jsonl(OUT / "banks" / "common_banks.jsonl.gz")
    for name in students():
        records += read_jsonl(OUT / "banks" / f"own_{name}.jsonl.gz")
    target = load(TARGET)
    vocab = target.config.vocab_size  # common full vocabulary (151,936 for both Qwen2.5 models; min() taken below)
    rows = []
    for dname in ["original"] + students():
        dm = load_draft(dname)
        vocab = min(vocab, dm.config.vocab_size)
        rows += Ev.evaluate_bank_metrics(target, {dname: dm}, tok, records, vocab)
        del dm
        free_cuda()
        log(f"bank metrics done for draft {dname}")
    write_jsonl(f, rows)


def stage_costs():
    f = OUT / "isolated_costs.json"
    if f.exists():
        return log("costs exist")
    from peft import PeftModel

    tok = load_tok()
    check_same_device(OUT)
    out = {}
    lens = (32, 64) if SMOKE else (64, 128, 256, 512)
    for dname in ["target", "original", students()[0]]:
        m = load(TARGET) if dname == "target" else load_draft(dname)
        out[dname] = Ev.isolated_costs(m, tok, prompt_lengths=lens)
        del m
        free_cuda()
    base = load(DRAFT)
    pm = PeftModel.from_pretrained(base, str(ckpt_dir("task3_adapters", students()[0]))).eval()
    out[f"unmerged_adapter_{students()[0]}"] = Ev.isolated_costs(pm, tok, prompt_lengths=lens)
    del pm, base
    free_cuda()
    save_json(f, out)


def stage_spec_bench():
    tok = load_tok()
    check_same_device(OUT)
    ps = prompts()
    eos = Dl.eos_ids(tok)
    target = load(TARGET)
    drafts = ["original"] + students()
    f = OUT / "spec_bench.jsonl"
    done_keys = {(r["draft"], r["gamma"], r["rep"], r["prompt_id"], r["mode"]) for r in read_jsonl(f)} if f.exists() else set()
    for rep in REPS:
        order_d = drafts if rep == 0 else drafts[::-1]  # counterbalance draft order across repetitions
        for dname in order_d:
            with Timer() as t_setup:
                dm = load_draft(dname)
                warm = [p for p in ps if p["domain"] == "math"][:2]
                for p in warm:  # untimed warm-up of both models and the sampler path
                    Ev.run_pair(target, dm, Dl.chat_ids(tok, p["text"]), 4, 16, eos, 0, "spec_first")
            append_jsonl(OUT / "spec_bench_setup.jsonl", {"draft": dname, "rep": rep, "load_and_warmup_s": t_setup.elapsed, "warmup_pairs": len(warm)})
            for gi, gamma in enumerate(GAMMAS):
                for mode, plist, cap, ign in (("primary_eos", ps, 64, False), ("fixed64_ignore_eos", [p for p in ps if p["domain"] == "math"][:N_DIAG], 64, True)):
                    for j, p in enumerate(plist):
                        key = (dname, gamma, rep, p["id"], mode)
                        if key in done_keys:
                            continue
                        seed = stable_int("spec", p["id"], rep, mode) % (2**31)
                        order = "spec_first" if (j + rep + gi) % 2 == 0 else "target_first"
                        r = Ev.run_pair(target, dm, Dl.chat_ids(tok, p["text"]), gamma, cap, eos, seed, order, ignore_eos=ign)
                        append_jsonl(f, {"draft": dname, "gamma": gamma, "rep": rep, "prompt_id": p["id"], "workload": p["workload"],
                                         "mode": mode, "seed": seed, "order": order, **r})
                log(f"spec_bench rep={rep} draft={dname} gamma={gamma} done")
            del dm
            free_cuda()
    # unmerged adapter wrapper timing (not the primary comparison)
    fu = OUT / "spec_bench_unmerged_adapter.jsonl"
    if not fu.exists():
        from peft import PeftModel

        pm = PeftModel.from_pretrained(load(DRAFT), str(ckpt_dir("task3_adapters", students()[0]))).eval()
        mg = load_draft(students()[0])
        for p in [p for p in ps if p["domain"] == "math"][:N_DIAG]:
            seed = stable_int("spec_unmerged", p["id"]) % (2**31)
            for label, dm in (("unmerged_peft", pm), ("merged", mg)):
                r = Ev.run_pair(target, dm, Dl.chat_ids(tok, p["text"]), 4, 64, eos, seed, "spec_first", ignore_eos=True)
                append_jsonl(fu, {"draft": f"{students()[0]}:{label}", "gamma": 4, "prompt_id": p["id"], **r})
        del pm, mg
        free_cuda()


def stage_standalone():
    f = OUT / "standalone_accuracy.jsonl"
    tok = load_tok()
    ps = prompts()
    eos = Dl.eos_ids(tok)
    done_keys = {(r["model"], r["rep"]) for r in read_jsonl(f)} if f.exists() else set()
    for mname in ["target_reference", "original"] + students():
        if all((mname, rep) in done_keys for rep in REPS):
            continue
        m = load(TARGET) if mname == "target_reference" else load_draft(mname)
        for rep in REPS:
            if (mname, rep) in done_keys:
                continue
            rows = []
            for dom, cap in (("math", 512), ("short", 32)):
                items = [p for p in ps if p["domain"] == dom]
                for b0 in range(0, len(items), 30):
                    chunk = items[b0:b0 + 30]
                    seed = stable_int("standalone", dom, rep, b0) % (2**31)
                    res = Dl.batched_sample(m, [Dl.chat_ids(tok, p["text"]) for p in chunk], [cap] * len(chunk), eos, seed, pad_id=tok.pad_token_id or 0)
                    for p, r in zip(chunk, res):
                        text = tok.decode(r["tokens"], skip_special_tokens=True)
                        rows.append({"prompt_id": p["id"], "workload": p["workload"], "n_tokens": len(r["tokens"]), "termination": r["termination"],
                                     "text": text, **Dl.score_response(p, text, r["termination"] == "cap")})
            append_jsonl(f, {"model": mname, "rep": rep, "rows": rows, "temperature": 1.0, "caps": {"math": 512, "short": 32}})
            log(f"standalone {mname} rep {rep}: acc={np.mean([r['correct'] for r in rows]):.3f}")
        del m
        free_cuda()


def stage_analysis():
    from pa4.t3_analysis import run_analysis

    run_analysis(OUT, students())


STAGES = {"checks": stage_checks, "sampler_tests": stage_sampler_tests, "banks": stage_banks, "teacher_pool": stage_teacher_pool,
          "distill": stage_distill, "student_banks": stage_student_banks, "bank_metrics": stage_bank_metrics, "costs": stage_costs,
          "spec_bench": stage_spec_bench, "standalone": stage_standalone, "analysis": stage_analysis}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES) + ["all"])
    a = ap.parse_args()
    save_json(OUT / "environment.json", environment_record())
    for s in (STAGES if a.stage == "all" else [a.stage]):
        log(f"##### task3 stage {s}")
        STAGES[s]()
        free_cuda()
