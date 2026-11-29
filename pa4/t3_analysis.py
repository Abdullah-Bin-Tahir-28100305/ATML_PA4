"""Task 3 analysis: distillation curves/costs, common-prefix alignment, speculative execution, cost model, accuracy."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .common import bootstrap_mean_diff, bootstrap_paired, load_json, log, read_jsonl, save_json
from .t3_eval import POS_BINS, break_even_alpha, projected_speedup

METRICS = ["fwd_kl", "rev_kl", "tv", "greedy_agree", "exp_accept"]


def workload_of(pid: str) -> str:
    if pid.startswith("GSM8K"):
        return "math"
    return "short_familiar" if "familiar" in pid else "short_shifted"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def distill_summary(out: Path, students):
    rows, logs = [], {}
    for s in students:
        f = out / "distill" / s / "train_log.json"
        if not f.exists():
            continue
        L = load_json(f)
        logs[s] = L
        c = L["costs"]
        rows.append({"student": s, "method": L["method"], "seed": L["seed"], "n_updates": L["n_updates"], "skipped_updates": L["n_skipped_updates"],
                     "scored_math": L["scored_tokens"]["math"], "scored_short": L["scored_tokens"]["short"],
                     "final_update_mean_kl": L["updates"][-1]["mean_kl"], "first_update_mean_kl": L["updates"][0]["mean_kl"],
                     "teacher_scoring_s": c["teacher_scoring_s"], "student_rollout_s": c["student_rollout_s"], "student_update_s": c["student_update_s"],
                     "teacher_pool_generation_s_shared": c.get("teacher_pool_generation_s_shared", 0.0), "merge_s": c.get("merge_s", 0.0),
                     "train_wall_s": L["total_wall_s"], "total_cost_s": L["total_wall_s"] + c.get("merge_s", 0) + c.get("teacher_pool_generation_s_shared", 0),
                     "peak_alloc_GB": (L["peak_alloc_bytes"] or 0) / 2**30, "trainable_adapter_params": L["param_counts"]["trainable_adapter_params"],
                     "total_params": L["param_counts"]["total_params"], "mean_resp_len_math": L["mean_response_len"]["math"],
                     "mean_resp_len_short": L["mean_response_len"]["short"],
                     "merged_vs_unmerged_max_abs_logit": max(d["max_abs_logit_diff"] for d in L["merged_vs_unmerged"])})
    _write_csv(out / "distill_summary.csv", rows)
    save_json(out / "distill_summary.json", rows)
    return logs, rows


def bank_summary(out: Path, students):
    f = out / "bank_metrics.jsonl.gz"
    if not f.exists():
        return None
    rows = read_jsonl(f)
    for r in rows:
        r["workload"] = workload_of(r["prompt_id"])
        r["pos_bin"] = next(f"[{a},{b}]" for a, b in POS_BINS if a <= r["position"] <= b)
    banks = sorted({r["bank"] for r in rows})
    drafts = sorted({r["draft"] for r in rows}, key=lambda d: (d != "original", d))
    table = []
    for bank in banks:
        for d in drafts:
            for wl in ("all", "math", "short_familiar", "short_shifted"):
                for pb in ("all", "[1,16]", "[17,32]", "[33,64]", "[65,192]"):
                    sub = [r for r in rows if r["bank"] == bank and r["draft"] == d and (wl == "all" or r["workload"] == wl) and (pb == "all" or r["pos_bin"] == pb)]
                    if not sub:
                        continue
                    row = {"bank": bank, "draft": d, "workload": wl, "pos_bin": pb, "n_positions": len(sub), "n_prompts": len({r["prompt_id"] for r in sub})}
                    for m in METRICS:
                        row[m] = float(np.mean([r[m] for r in sub]))
                    table.append(row)
    _write_csv(out / "bank_metrics_table.csv", table)
    # seed dispersion per method (short positions 1-64 = the main bank region; long 65-192 separately)
    disp = {}
    for bank in banks:
        for method in ("off_policy", "on_policy"):
            for region, ok in (("pos1-64", lambda p: p <= 64), ("pos65-192", lambda p: p > 64)):
                vals = {m: [] for m in METRICS}
                for s in [x for x in students if x.startswith(method)]:
                    sub = [r for r in rows if r["bank"] == bank and r["draft"] == s and ok(r["position"])]
                    for m in METRICS:
                        if sub:
                            vals[m].append(float(np.mean([r[m] for r in sub])))
                disp[f"{bank}|{method}|{region}"] = {m: {"per_seed": v, "mean": float(np.mean(v)) if v else None,
                                                          "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None} for m, v in vals.items()}
    save_json(out / "bank_seed_dispersion.json", disp)
    # paired (same prefix) comparisons: each trained draft vs original, on vs off per seed, on the shared banks
    comp = {}

    def keyed(bank, d):
        return {(r["prompt_id"], r["position"]): r for r in rows if r["bank"] == bank and r["draft"] == d}

    for bank in banks:
        pairs = [(s, "original") for s in students] + [(f"on_policy_s{sd}", f"off_policy_s{sd}") for sd in (6304, 6305)]
        for a, b in pairs:
            A, B = keyed(bank, a), keyed(bank, b)
            common = sorted(set(A) & set(B))
            if not common:
                continue
            # resample prompts (clusters) by averaging per prompt first
            pids = sorted({k[0] for k in common})
            pa = [np.mean([A[k]["exp_accept"] for k in common if k[0] == p]) for p in pids]
            pb = [np.mean([B[k]["exp_accept"] for k in common if k[0] == p]) for p in pids]
            comp[f"{bank}: {a} - {b} [exp_accept, prompt-clustered]"] = bootstrap_mean_diff(pa, pb, n_boot=5000)
    save_json(out / "bank_paired_comparisons.json", comp)
    # distributional-consistency control: teacher vs exact speculative bank (same target law)
    cons = {}
    seqf = out / "banks" / "common_bank_sequences.json"
    if seqf.exists():
        from scipy import stats

        sq = load_json(seqf)["sequences"]
        lt = [len(v["tokens"]) for v in sq["teacher"].values()]
        ls = [len(v["tokens"]) for v in sq["exact_spec_original_gamma4"].values()]
        lo = [len(v["tokens"]) for v in sq["original_draft"].values()]
        cons["response_length"] = {"teacher_mean": float(np.mean(lt)), "spec_mean": float(np.mean(ls)), "original_draft_mean": float(np.mean(lo)),
                                   "mannwhitney_teacher_vs_spec_p": float(stats.mannwhitneyu(lt, ls).pvalue),
                                   "mannwhitney_teacher_vs_draft_p": float(stats.mannwhitneyu(lt, lo).pvalue),
                                   "eos_rate_teacher": float(np.mean([v["termination"] == "eos" for v in sq["teacher"].values()])),
                                   "eos_rate_spec": float(np.mean([v["termination"] == "eos" for v in sq["exact_spec_original_gamma4"].values()]))}
        for d in drafts:
            T = keyed("teacher", d)
            Sx = keyed("exact_spec_original_gamma4", d)
            pt = {}
            for (pid, pos), r in T.items():
                pt.setdefault(pid, []).append(r["exp_accept"])
            ps_ = {}
            for (pid, pos), r in Sx.items():
                ps_.setdefault(pid, []).append(r["exp_accept"])
            common = sorted(set(pt) & set(ps_))
            cons[f"exp_accept_teacher_minus_spec[{d}]"] = bootstrap_mean_diff([np.mean(pt[p]) for p in common], [np.mean(ps_[p]) for p in common], n_boot=5000)
    save_json(out / "distributional_consistency.json", {"note": "independent samples of the same target-prefix law; paired by prompt only", **cons})
    # aligned prefix-level disagreements: largest |TV_on - TV_off| on the teacher bank
    A, B = keyed("teacher", "on_policy_s6304"), keyed("teacher", "off_policy_s6304")
    common = sorted(set(A) & set(B), key=lambda k: -abs(A[k]["tv"] - B[k]["tv"]))[:12]
    recs = {(r["prompt_id"], r["position"]): r for r in read_jsonl(out / "banks" / "common_banks.jsonl.gz") if r["bank"] == "teacher"}
    save_json(out / "prefix_disagreements.json", [{"prompt_id": k[0], "position": k[1], "tv_on": A[k]["tv"], "tv_off": B[k]["tv"],
                                                    "prefix_token_ids": recs[k]["response_prefix_token_ids"] if k in recs else None} for k in common])
    return table


def spec_summary(out: Path, students):
    f = out / "spec_bench.jsonl"
    if not f.exists():
        return None
    rows = read_jsonl(f)
    costs = load_json(out / "isolated_costs.json") if (out / "isolated_costs.json").exists() else None
    table, boot = [], {}
    drafts = ["original"] + students
    for mode in ("primary_eos", "fixed64_ignore_eos"):
        for d in drafts:
            for g in (2, 4):
                for wl in ("all", "math", "short_familiar", "short_shifted"):
                    sub = [r for r in rows if r["mode"] == mode and r["draft"] == d and r["gamma"] == g and (wl == "all" or r["workload"] == wl)]
                    if not sub:
                        continue
                    sp = [r["spec"] for r in sub]
                    tg = [r["target_only"] for r in sub]
                    acc = sum(s["accepted"] for s in sp)
                    ex = sum(s["examined"] for s in sp)
                    pr = sum(s["proposed"] for s in sp)
                    nout = sum(s["n_out"] for s in sp)
                    rounds = sum(s["rounds"] for s in sp)
                    tsum = {k: sum(s["times_s"][k] for s in sp) for k in ("prefill", "draft", "verify", "accept", "rollback", "total")}
                    row = {"mode": mode, "draft": d, "gamma": g, "workload": wl, "n_runs": len(sub),
                           "acc_per_examined": acc / ex if ex else None, "acc_per_proposed": acc / pr if pr else None,
                           "mean_accepted_per_verification": acc / sum(s["target_passes"] for s in sp),
                           "target_passes_per_token": sum(s["target_passes"] for s in sp) / nout,
                           "target_only_passes_per_token": sum(t["target_passes"] for t in tg) / sum(t["n_out"] for t in tg),
                           "draft_passes_per_token": sum(s["draft_passes"] for s in sp) / nout,
                           "mean_out_tokens_spec": nout / len(sub), "mean_out_tokens_target": float(np.mean([t["n_out"] for t in tg])),
                           "eos_rate_spec": float(np.mean([s["stop"] == "eos" for s in sp])), "cap_rate_spec": float(np.mean([s["stop"] == "cap" for s in sp])),
                           "tok_s_spec": float(np.mean([s["tok_per_s_total"] for s in sp])), "tok_s_target": float(np.mean([t["tok_per_s_total"] for t in tg])),
                           "mean_throughput_ratio": float(np.mean([r["throughput_ratio_total"] for r in sub])),
                           "mean_latency_ratio": float(np.mean([r["latency_ratio"] for r in sub])),
                           "latency_spec_s": float(np.mean([s["times_s"]["total"] for s in sp])), "latency_target_s": float(np.mean([t["times_s"]["total"] for t in tg])),
                           "peak_alloc_spec_GB": float(np.max([s["peak"].get("peak_allocated_bytes", 0) for s in sp])) / 2**30,
                           "peak_alloc_target_GB": float(np.max([t["peak"].get("peak_allocated_bytes", 0) for t in tg])) / 2**30,
                           **{f"ms_per_round_{k}": 1000 * tsum[k] / rounds for k in ("draft", "verify", "accept", "rollback")},
                           "prefill_ms_per_run": 1000 * tsum["prefill"] / len(sub),
                           "host_overhead_ms_per_run": 1000 * float(np.mean([s["host_overhead_s"] for s in sp]))}
                    if costs and wl == "all":
                        L = sorted(costs["target"], key=int)
                        Lm = L[len(L) // 2]
                        tstep = costs["target"][Lm]["step1"]["mean"]
                        dkey = d if d in costs else ("original" if d == "original" else students[0])
                        c = costs[dkey][Lm]["step1"]["mean"] / tstep
                        v = costs["target"][Lm][f"verify{g + 1}"]["mean"] / tstep
                        a = row["acc_per_examined"] or 0.0
                        row.update(cost_c=c, cost_v_gamma=v, cost_context_len=int(Lm), alpha_used=a, projected_speedup=projected_speedup(a, g, c, v),
                                   measured_speedup=row["mean_throughput_ratio"], break_even_alpha=break_even_alpha(g, c, v),
                                   cost_c_source=dkey)
                    table.append(row)
                    if wl == "all":
                        pids = sorted({r["prompt_id"] for r in sub})
                        per = [np.mean([r["throughput_ratio_total"] for r in sub if r["prompt_id"] == p]) for p in pids]
                        boot[f"{mode}|{d}|g{g}|throughput_ratio_vs_1"] = bootstrap_paired(per, [1.0] * len(per), lambda x, y: float(np.mean(x) - 1.0), n_boot=5000)
    # paired draft comparisons (per prompt, rep-averaged)
    def per_prompt(d, g, key, mode="primary_eos"):
        sub = [r for r in rows if r["mode"] == mode and r["draft"] == d and r["gamma"] == g]
        out = {}
        for r in sub:
            s = r["spec"]
            v = r["throughput_ratio_total"] if key == "ratio" else (s["accepted"] / s["examined"] if s["examined"] else np.nan)
            out.setdefault(r["prompt_id"], []).append(v)
        return {k: np.nanmean(v) for k, v in out.items()}

    for g in (2, 4):
        for key in ("ratio", "acc"):
            for a, b in [(s, "original") for s in students] + [("on_policy_s6304", "off_policy_s6304"), ("on_policy_s6305", "off_policy_s6305")]:
                A, B = per_prompt(a, g, key), per_prompt(b, g, key)
                common = sorted(k for k in set(A) & set(B) if np.isfinite(A[k]) and np.isfinite(B[k]))
                if common:
                    boot[f"g{g}|{key}|{a} - {b}"] = bootstrap_mean_diff([A[k] for k in common], [B[k] for k in common], n_boot=5000)
    _write_csv(out / "spec_table.csv", table)
    save_json(out / "spec_table.json", table)
    save_json(out / "spec_bootstrap.json", {"unit": "prompt (reps averaged), 5,000 resamples", **boot})
    # output-length bins
    lb = []
    for d in drafts:
        for g in (2, 4):
            for lo, hi in ((1, 8), (9, 32), (33, 64)):
                sub = [r for r in rows if r["mode"] == "primary_eos" and r["draft"] == d and r["gamma"] == g and lo <= r["spec"]["n_out"] <= hi]
                if sub:
                    lb.append({"draft": d, "gamma": g, "out_len_bin": f"[{lo},{hi}]", "n": len(sub),
                               "acc_per_examined": sum(r["spec"]["accepted"] for r in sub) / max(1, sum(r["spec"]["examined"] for r in sub)),
                               "mean_throughput_ratio": float(np.mean([r["throughput_ratio_total"] for r in sub]))})
    _write_csv(out / "spec_by_output_length.csv", lb)
    # unmerged adapter overhead
    fu = out / "spec_bench_unmerged_adapter.jsonl"
    if fu.exists():
        u = read_jsonl(fu)
        save_json(out / "unmerged_vs_merged.json", {lab: {"mean_draft_ms_per_round": 1000 * float(np.mean([r["spec"]["times_s"]["draft"] / r["spec"]["rounds"] for r in u if r["draft"].endswith(lab)])),
                                                          "mean_latency_s": float(np.mean([r["spec"]["times_s"]["total"] for r in u if r["draft"].endswith(lab)]))}
                                                    for lab in ("unmerged_peft", "merged")})
    return table


def standalone_summary(out: Path):
    f = out / "standalone_accuracy.jsonl"
    if not f.exists():
        return None
    res = []
    by_model = {}
    for blk in read_jsonl(f):
        by_model.setdefault(blk["model"], []).extend([dict(r, rep=blk["rep"]) for r in blk["rows"]])
    for m, rows in by_model.items():
        for wl in ("math", "short_familiar", "short_shifted"):
            sub = [r for r in rows if r["workload"] == wl]
            row = {"model": m, "workload": wl, "n": len(sub), "accuracy": float(np.mean([r["correct"] for r in sub])),
                   "truncated_rate": float(np.mean([r["truncated"] for r in sub])), "mean_tokens": float(np.mean([r["n_tokens"] for r in sub]))}
            if wl == "math":
                row["unextractable_rate"] = float(np.mean([not r["extractable"] for r in sub]))
            else:
                row["format_compliance"] = float(np.mean([r["format_compliant"] for r in sub]))
            res.append(row)
    _write_csv(out / "standalone_accuracy.csv", res)
    return res


def run_analysis(out: Path, students):
    logs, drows = distill_summary(out, students)
    bank = bank_summary(out, students)
    spec = spec_summary(out, students)
    stand = standalone_summary(out)
    # deployment break-even
    be = []
    if spec and drows:
        for d in drows:
            for g in (2, 4):
                r = [x for x in spec if x["mode"] == "primary_eos" and x["draft"] == d["student"] and x["gamma"] == g and x["workload"] == "all"]
                if r:
                    saving = r[0]["latency_target_s"] - r[0]["latency_spec_s"]
                    be.append({"student": d["student"], "gamma": g, "upfront_cost_s": d["total_cost_s"], "saving_per_request_s": saving,
                               "break_even_requests": d["total_cost_s"] / saving if saving > 0 else None,
                               "note": "saving relative to adjacent target-only runs on the 120-prompt EOS-aware benchmark (64-token cap)"})
    save_json(out / "deployment_break_even.json", be)
    # expected one-token acceptance on common prefix banks vs measured acceptance on speculative trajectories
    evm = []
    bf = out / "bank_metrics.jsonl.gz"
    if spec and bf.exists():
        brow = read_jsonl(bf)
        for d in ["original"] + students:
            r = {"draft": d}
            for bank in ("teacher", "exact_spec_original_gamma4", "original_draft"):
                sub = [x["exp_accept"] for x in brow if x["draft"] == d and x["bank"] == bank and x["position"] <= 64]
                r[f"exp_accept_{bank}_pos1-64"] = float(np.mean(sub)) if sub else None
            for g in (2, 4):
                m = [x for x in spec if x["mode"] == "primary_eos" and x["draft"] == d and x["gamma"] == g and x["workload"] == "all"]
                r[f"measured_acc_per_examined_g{g}"] = m[0]["acc_per_examined"] if m else None
                r[f"target_passes_per_token_g{g}"] = m[0]["target_passes_per_token"] if m else None
            evm.append(r)
    _write_csv(out / "expected_vs_measured_acceptance.csv", evm)
    try:
        plt = _plt()
        (out / "figures").mkdir(exist_ok=True)
        if logs:
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
            for i, sd in enumerate((6304, 6305)):
                for m in ("off_policy", "on_policy"):
                    L = logs.get(f"{m}_s{sd}")
                    if L:
                        ax[i].plot([u["scored_tokens_cum"] for u in L["updates"]], [u["mean_kl"] for u in L["updates"]], label=m, lw=0.9)
                ax[i].set_xlabel("teacher-scored response tokens"); ax[i].set_ylabel("mean forward KL per token (update)")
                ax[i].set_title(f"seed {sd}"); ax[i].set_yscale("log"); ax[i].legend()
            fig.tight_layout(); fig.savefig(out / "figures" / "kd_curves.png", dpi=150); plt.close(fig)
        if spec:
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
            for d in ["original"] + students:
                for g, mk in ((2, "o"), (4, "s")):
                    r = [x for x in spec if x["mode"] == "primary_eos" and x["draft"] == d and x["gamma"] == g and x["workload"] == "all"]
                    if r and "projected_speedup" in r[0]:
                        ax[0].scatter(r[0]["projected_speedup"], r[0]["measured_speedup"], marker=mk)
                        ax[0].annotate(f"{d} g{g}", (r[0]["projected_speedup"], r[0]["measured_speedup"]), fontsize=6)
                        ax[1].scatter(g, r[0]["acc_per_examined"], marker=mk)
            ax[0].plot([0, 2], [0, 2], "k:"); ax[0].set_xlabel("model-projected speedup"); ax[0].set_ylabel("measured throughput ratio (mean over prompts)")
            ax[1].set_xlabel("gamma"); ax[1].set_ylabel("accepted / examined")
            fig.tight_layout(); fig.savefig(out / "figures" / "speedup_projected_vs_measured.png", dpi=150); plt.close(fig)
    except Exception as e:  # pragma: no cover
        log("plot failed", e)
    log("task3 analysis written")
