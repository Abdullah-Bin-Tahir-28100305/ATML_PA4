#!/usr/bin/env python
"""Post-hoc analysis fixes (CPU only; no model is run, only saved result files are read).

1. Task 3 short-form scoring: "correct" was exact string match, which made it identical to format compliance.
   Adds `contains_correct` = gold answer appears as a whole word/number in the response (case-insensitive);
   exact match is kept and reported as `format_exact`.
2. Task 3 cost model: c and v_gamma were read from ONE context length of noisy isolated timings (giving
   identical-architecture drafts different c). Recomputed from in-run timings of the 120-prompt benchmark
   (draft time per draft forward pass, verification time per target pass, target-only time per step), plus an
   isolated-timing estimate averaged over all measured context lengths.
3. Task 2B B3 statistics: the earlier bootstrap resampled test queries pooled over seeds (overconfident when a
   model is bimodal across seeds). Adds per-seed tables and seed-level summaries (seed = unit of replication).
4. Clearer figures (Task 1 quantization + calibration plots, Task 2B seed-level K=16 plot, Task 2C breakdown
   legend, Task 3 KD curves with moving average, Task 3 projected-vs-measured speedup with legends).
Original result files are never overwritten except figures; new files carry a `_fixed` / `_rescored` suffix.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(os.environ.get("PA4_RESULTS", "results")).resolve()
DATA = Path(os.environ.get("PA4_DATA", "external/atml-pa4-datasets")).resolve()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def jload(p):
    with open(p) as f:
        return json.load(f)


def jsave(p, o):
    with open(p, "w") as f:
        json.dump(o, f, indent=2)


def wcsv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def bootstrap_diff(a, b, n=10000, seed=6304):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return {"point": float(a.mean() - b.mean()), "ci_low": float(np.quantile(d, .025)), "ci_high": float(np.quantile(d, .975)), "n": int(len(a))}


log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.append(s)


# ===================================================================================== 1. short-form rescoring
def fix_short_form():
    T3 = RES / "task3"
    gold = {x["id"]: x for x in jl(DATA / "data" / "short_form" / "short_test.jsonl")}

    def contains(ans, text):
        return re.search(r"(?<![A-Za-z0-9])" + re.escape(ans.strip().lower()) + r"(?![A-Za-z0-9])", text.lower()) is not None

    blocks = jl(T3 / "standalone_accuracy.jsonl")
    per = defaultdict(lambda: defaultdict(list))
    rescored_rows = []
    for b in blocks:
        for r in b["rows"]:
            rec = {"model": b["model"], "rep": b["rep"], "prompt_id": r["prompt_id"], "workload": r["workload"], "truncated": r["truncated"]}
            if r["workload"].startswith("short"):
                g = gold[r["prompt_id"]]
                rec.update(gold=g["answer"], family=g["family"], contains_correct=int(contains(g["answer"], r["text"])),
                           format_exact=int(r["correct"]), format_compliant=int(r["format_compliant"]), text=r["text"])
            else:
                rec.update(contains_correct=int(r["correct"]), format_exact=None, pred=r.get("pred"))
            rescored_rows.append(rec)
            per[b["model"]][r["workload"]].append(rec)
    out = []
    for m, d in per.items():
        for w in ("math", "short_familiar", "short_shifted"):
            v = d.get(w, [])
            if not v:
                continue
            row = {"model": m, "workload": w, "n": len(v), "accuracy": float(np.mean([x["contains_correct"] for x in v])),
                   "truncated_rate": float(np.mean([x["truncated"] for x in v]))}
            if w.startswith("short"):
                row["format_exact_rate"] = float(np.mean([x["format_exact"] for x in v]))
                row["format_compliant_rate"] = float(np.mean([x["format_compliant"] for x in v]))
                for fam in sorted({x["family"] for x in v}):
                    row[f"accuracy_family{fam}"] = float(np.mean([x["contains_correct"] for x in v if x["family"] == fam]))
            out.append(row)
    wcsv(T3 / "standalone_accuracy_rescored.csv", out)
    with open(T3 / "standalone_accuracy_rescored_per_example.jsonl", "w") as f:
        for r in rescored_rows:
            f.write(json.dumps(r) + "\n")
    # paired comparisons vs the original draft (per prompt, reps averaged)
    comp = {}

    def pp(model, w):
        d = defaultdict(list)
        for x in per[model][w]:
            d[x["prompt_id"]].append(x["contains_correct"])
        return {k: np.mean(v) for k, v in d.items()}

    for m in [k for k in per if k not in ("original", "target_reference")]:
        for w in ("math", "short_familiar", "short_shifted"):
            A, B = pp(m, w), pp("original", w)
            ks = sorted(set(A) & set(B))
            comp[f"{m} - original [{w}]"] = bootstrap_diff([A[k] for k in ks], [B[k] for k in ks])
    jsave(T3 / "standalone_accuracy_rescored_paired.json", {"unit": "prompt (2 reps averaged), 10,000 resamples", **comp})
    say("\n[1] Task 3 short-form accuracy re-scored (contains-answer); exact match kept as format_exact_rate")
    for r in out:
        if r["workload"].startswith("short"):
            say(f"    {r['model']:18s} {r['workload']:15s} accuracy {r['accuracy']:.3f}  (old exact-match {r['format_exact_rate']:.3f})")


# ===================================================================================== 2. cost model
def projected(a, g, c, v):
    return (1 + sum(a ** j for j in range(1, g + 1))) / (g * c + v)


def break_even(g, c, v):
    f = lambda a: 1 + sum(a ** j for j in range(1, g + 1)) - (g * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi


def fix_cost_model():
    T3 = RES / "task3"
    rows = jl(T3 / "spec_bench.jsonl")
    iso = jload(T3 / "isolated_costs.json")
    drafts = ["original", "off_policy_s6304", "on_policy_s6304", "off_policy_s6305", "on_policy_s6305"]
    iso_t = np.mean([v["step1"]["mean"] for v in iso["target"].values()])
    out = []
    for mode in ("primary_eos", "fixed64_ignore_eos"):
        for d in drafts:
            for g in (2, 4):
                sub = [r for r in rows if r["mode"] == mode and r["draft"] == d and r["gamma"] == g]
                if not sub:
                    continue
                sp = [r["spec"] for r in sub]
                tg = [r["target_only"] for r in sub]
                t_draft_pass = sum(s["times_s"]["draft"] for s in sp) / sum(s["draft_passes"] for s in sp)
                t_verify_pass = sum(s["times_s"]["verify"] for s in sp) / sum(s["target_passes"] for s in sp)
                t_target_step = sum(t["times_s"]["verify"] for t in tg) / sum(t["target_passes"] for t in tg)
                c_run, v_run = t_draft_pass / t_target_step, t_verify_pass / t_target_step
                alpha = sum(s["accepted"] for s in sp) / sum(s["examined"] for s in sp)
                ikey = d if d in iso else ("original" if d == "original" else next(k for k in iso if k not in ("target", "original") and not k.startswith("unmerged")))
                c_iso = np.mean([v["step1"]["mean"] for v in iso[ikey].values()]) / iso_t
                v_iso = np.mean([v[f"verify{g + 1}"]["mean"] for v in iso["target"].values()]) / iso_t
                measured = float(np.mean([r["throughput_ratio_total"] for r in sub]))
                # decode-only measured ratio (excludes prefill, which speculative decoding cannot accelerate)
                dec = [(s["n_out"] / (s["times_s"]["total"] - s["times_s"]["prefill"])) / (t["n_out"] / (t["times_s"]["total"] - t["times_s"]["prefill"]))
                       for s, t in zip(sp, tg) if s["times_s"]["total"] > s["times_s"]["prefill"] and t["times_s"]["total"] > t["times_s"]["prefill"]]
                host = float(np.mean([s["host_overhead_s"] for s in sp]))
                out.append({"mode": mode, "draft": d, "gamma": g, "alpha_acc_per_examined": alpha,
                            "c_inrun": c_run, "v_inrun": v_run, "projected_speedup_inrun": projected(alpha, g, c_run, v_run),
                            "break_even_alpha_inrun": break_even(g, c_run, v_run),
                            "c_isolated_avg_lengths": c_iso, "v_isolated_avg_lengths": v_iso,
                            "projected_speedup_isolated_avg": projected(alpha, g, c_iso, v_iso),
                            "break_even_alpha_isolated_avg": break_even(g, c_iso, v_iso),
                            "measured_throughput_ratio_total": measured, "measured_throughput_ratio_decode_only": float(np.mean(dec)),
                            "draft_ms_per_pass": 1000 * t_draft_pass, "verify_ms_per_pass": 1000 * t_verify_pass,
                            "target_only_ms_per_step": 1000 * t_target_step, "host_overhead_ms_per_run": 1000 * host, "n_runs": len(sub)})
    wcsv(T3 / "spec_cost_model_fixed.csv", out)
    jsave(T3 / "spec_cost_model_fixed.json", {"note": "c = draft forward-pass time / target-only step time; v_gamma = verification-pass time / target-only "
                                                      "step time; in-run values come from the timed benchmark trajectories themselves; isolated values "
                                                      "average all four measured context lengths (the earlier table used only L=256).", "rows": out})
    say("\n[2] Task 3 cost model recomputed (primary EOS-aware benchmark)")
    for r in out:
        if r["mode"] == "primary_eos":
            be = r["break_even_alpha_inrun"]
            say(f"    {r['draft']:17s} g={r['gamma']}  c={r['c_inrun']:.2f} v={r['v_inrun']:.2f} alpha={r['alpha_acc_per_examined']:.3f}  "
                f"projected {r['projected_speedup_inrun']:.2f}  measured {r['measured_throughput_ratio_total']:.2f} (decode-only "
                f"{r['measured_throughput_ratio_decode_only']:.2f})  break-even alpha {('%.3f' % be) if be is not None else 'none (<=1 impossible)'}")
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cols = dict(zip(drafts, ["#444444", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]))
    for r in out:
        if r["mode"] != "primary_eos":
            continue
        mk = "o" if r["gamma"] == 2 else "s"
        ax[0].scatter(r["projected_speedup_inrun"], r["measured_throughput_ratio_total"], c=cols[r["draft"]], marker=mk, s=45)
        ax[0].scatter(r["projected_speedup_inrun"], r["measured_throughput_ratio_decode_only"], facecolors="none", edgecolors=cols[r["draft"]], marker=mk, s=45)
    lo = min(min(r["projected_speedup_inrun"], r["measured_throughput_ratio_total"]) for r in out) - 0.05
    hi = max(max(r["projected_speedup_inrun"], r["measured_throughput_ratio_decode_only"]) for r in out) + 0.05
    ax[0].plot([lo, hi], [lo, hi], "k:", lw=1)
    ax[0].axhline(1, color="grey", lw=0.6)
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi)
    ax[0].set_xlabel("projected speedup (in-run c, v; measured alpha)"); ax[0].set_ylabel("measured throughput ratio (spec / target-only)")
    ax[0].set_title("filled: incl. prefill   hollow: decode only   o: gamma=2   s: gamma=4", fontsize=8)
    for d in drafts:
        for mode, ls in (("primary_eos", "-"), ("fixed64_ignore_eos", "--")):
            pts = [(r["gamma"], r["alpha_acc_per_examined"]) for r in out if r["draft"] == d and r["mode"] == mode]
            ax[1].plot(*zip(*sorted(pts)), ls, marker="o", color=cols[d], label=d if mode == "primary_eos" else None)
    ax[1].set_xticks([2, 4]); ax[1].set_xlabel("gamma"); ax[1].set_ylabel("accepted / examined proposals")
    ax[1].set_title("solid: EOS-aware benchmark (120 prompts x 2 reps)   dashed: fixed-64 (24 x 2)", fontsize=8)
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(T3 / "figures" / "speedup_projected_vs_measured.png", dpi=160); plt.close(fig)


# ===================================================================================== 3. Task 2B per-seed
def fix_b3():
    TB = RES / "task2" / "partB"
    seeds = [6304, 6305, 6306]
    runs = sorted({p.name.rsplit("_s", 1)[0] for p in (TB / "runs").iterdir()})
    rows = []
    for name in runs:
        for s in seeds:
            f = TB / "runs" / f"{name}_s{s}" / "final.json"
            if not f.exists():
                continue
            r = jload(f)
            for K in (4, 8, 16):
                row = {"run": name, "seed": s, "K_train": r["K_train"], "K_eval": K}
                for reg in ("near", "far", "mixed"):
                    row[f"{reg}_acc"] = r["test"][f"K{K}_{reg}"]["acc"]
                row["final_train_ce"] = float(np.mean([c["loss"] for c in r["train_curve"][-10:]]))
                row["ln_K_train"] = math.log(r["K_train"])
                row["at_plateau"] = int(abs(row["final_train_ce"] - math.log(r["K_train"])) < 0.25 or row["final_train_ce"] > math.log(r["K_train"]))
                rows.append(row)
    wcsv(TB / "accuracy_per_seed.csv", rows)

    def acc(name, s, sel):
        z = np.load(TB / "runs" / f"{name}_s{s}" / "test_per_query.npz")
        m = sel(z["distance"], z["K"])
        return float(z["correct"][m].mean())

    sels = {"K16_far(d>=128)": lambda d, K: (K == 16) & (d >= 128), "K16_near(d<64)": lambda d, K: (K == 16) & (d < 64), "K16_all": lambda d, K: K == 16}
    comps = {}
    for a, b in (("hybrid_K16_mixed", "linear_K16_mixed"), ("hybrid_K16_mixed", "window64_K16_mixed"), ("hybrid_K16_mixed", "dense_K16_mixed"),
                 ("linear_K16_mixed", "dense_K16_mixed"), ("window64_K16_mixed", "dense_K16_mixed")):
        for sn, sel in sels.items():
            pa = [acc(a, s, sel) for s in seeds]
            pb = [acc(b, s, sel) for s in seeds]
            d = [x - y for x, y in zip(pa, pb)]
            comps[f"{a} - {b} [{sn}]"] = {"per_seed_a": pa, "per_seed_b": pb, "per_seed_diff": d, "mean_diff": float(np.mean(d)),
                                          "sd_diff": float(np.std(d, ddof=1)), "min_diff": float(min(d)), "max_diff": float(max(d)),
                                          "n_seeds_a_better": int(sum(x > 0 for x in d))}
    jsave(TB / "b3_per_seed_comparisons.json", {"note": "seed is the unit of replication (n=3). Supersedes the query-level pooled bootstrap in "
                                                        "b3_paired_comparisons.json, which ignores between-seed variance and is overconfident for "
                                                        "bimodal outcomes (e.g. dense_K16_mixed solves the task in 1 of 3 seeds).", **comps})
    say("\n[3] Task 2B seed-level comparisons (n=3 seeds; per-seed differences in accuracy points)")
    for k, v in comps.items():
        if "all" in k:
            say(f"    {k:55s} mean {100 * v['mean_diff']:+6.1f}  per-seed {[round(100 * x, 1) for x in v['per_seed_diff']]}")
    # seed-level figure at K=16
    models = ["dense_K16_mixed", "dense_K16_near", "window64_K16_near", "window64_K16_mixed", "linear_K16_mixed", "dilated_K16_mixed", "hybrid_K16_mixed"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.095
    for i, regime in enumerate(("near", "far", "mixed")):
        for j, s in enumerate(seeds):
            vals = [next(r[f"{regime}_acc"] for r in rows if r["run"] == m and r["seed"] == s and r["K_eval"] == 16) for m in models]
            ax.bar(np.arange(len(models)) + (i * 3 + j - 4) * w, vals, w, color=["C0", "C1", "C2"][i], alpha=[1, .7, .45][j],
                   label=f"{regime} (seed {s})")
    ax.axhline(1 / 16, color="k", ls=":", lw=1, label="1/K (value-only plateau)")
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, fontsize=7)
    ax.set_ylabel("test accuracy at K=16"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Seed-level MQAR accuracy at K=16 (every seed shown; seed means hide bimodality)", fontsize=9)
    fig.tight_layout(); fig.savefig(TB / "figures" / "seed_level_accuracy_K16.png", dpi=160); plt.close(fig)


# ===================================================================================== 4. other figures
def fix_figures():
    T1 = RES / "task1"
    rows = {r["condition"]: r for r in jload(T1 / "summary_table.json")}
    base = rows["fp16"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (suite, title) in enumerate((("wikitext2_ppl", "WikiText-2 test (50,000 scored tokens)"), ("c4val_ppl", "C4 validation (50,000 scored tokens)"))):
        for tag, lab, mk in (("Q1", "Q1 RTN", "o-"), ("Q2", "Q2 AWQ-style", "s-")):
            ks = [f"{tag}_b{b}" for b in (3, 4, 8) if f"{tag}_b{b}" in rows]
            ax[i].plot([rows[k]["storage_total_MB"] for k in ks], [rows[k][suite] for k in ks], mk, label=lab)
            for k in ks:
                ax[i].annotate(k[-2:].replace("b", "") + "-bit", (rows[k]["storage_total_MB"], rows[k][suite]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        q3 = [k for k in ("Q3_int4budget", "Q3_int3budget") if k in rows]
        ax[i].plot([rows[k]["storage_total_MB"] for k in q3], [rows[k][suite] for k in q3], "D", color="C2", label="Q3 mixed (same bytes as Q2)")
        ax[i].plot(base["storage_total_MB"], base[suite], "k*", ms=10, label="FP16")
        ax[i].set_yscale("log"); ax[i].set_title(title, fontsize=9)
        ax[i].set_xlabel("total stored model size (MiB)"); ax[i].set_ylabel("perplexity (log scale)")
    ax[0].legend(fontsize=7)
    fig.text(0.5, 0.005, "size = packed integers + group metadata + FP16 excluded parameters (embedding counted once)", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(T1 / "figures" / "quant_quality_vs_bytes.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"baseline": "k", "prune": "C0", "quant": "C1"}
    for kind in ("baseline", "prune", "quant"):
        sel = [r for r in rows.values() if r["kind"] == kind]
        ax[0].scatter([r["calib_nll"] for r in sel], [r["wikitext2_nll"] for r in sel], c=colors[kind], label=kind, s=25)
        ax[1].scatter([math.log(r["dev_ppl"]) for r in sel], [r["c4val_nll"] for r in sel], c=colors[kind], label=kind, s=25)
    for n in ("P1_magnitude_s75", "P2_wanda_s75", "P3_s75", "P1_magnitude_s50"):
        if n in rows:
            ax[0].annotate(n, (rows[n]["calib_nll"], rows[n]["wikitext2_nll"]), fontsize=7, xytext=(4, -8), textcoords="offset points")
    for a, xl, yl in ((ax[0], "calibration NLL (128 x 511 C4-train tokens)", "WikiText-2 mean NLL"),
                      (ax[1], "dev log-perplexity (32 x 511 C4-train tokens)", "C4-validation mean NLL")):
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(xl); a.set_ylabel(yl); a.legend(fontsize=7)
        lims = [min(a.get_xlim()[0], a.get_ylim()[0]), max(a.get_xlim()[1], a.get_ylim()[1])]
        a.plot(lims, lims, "k:", lw=0.6)
    fig.suptitle("Calibration-side criteria vs held-out quality across all 18 conditions (log-log)", fontsize=9)
    fig.tight_layout(); fig.savefig(T1 / "figures" / "calibration_vs_heldout.png", dpi=160); plt.close(fig)
    # Task 2C breakdown legend outside
    TC = RES / "task2" / "partC"
    br = jload(TC / "breakdowns.json")["factor_breakdowns"]
    pols = ["fp16_full", "evict_sink_recent", "evict_question", "int4_tokenwise", "int4_channelK_tokenV", "hybrid_q_int2"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for i, (fac, vals) in enumerate((("target_tokens", (2048, 4096)), ("position", ("start", "middle", "end")), ("distractors", (0, 2, 8)))):
        x = np.arange(len(vals))
        w = 0.8 / len(pols)
        for j, p in enumerate(pols):
            ax[i].bar(x + j * w, [br[f"{fac}={v}"][p]["correct"] for v in vals], w, label=p)
        ax[i].set_xticks(x + 0.4 - w / 2); ax[i].set_xticklabels([str(v) for v in vals]); ax[i].set_xlabel(fac)
        ax[i].set_ylabel("exact-match accuracy"); ax[i].set_ylim(0, 1.05)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("KV retrieval at the matched INT4 byte budget (180 prompts; 60-90 per bar). int4_tokenwise = 0 everywhere", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(TC / "figures" / "kv_breakdowns.png", dpi=160); plt.close(fig)
    # Task 3 KD curves with moving average
    T3 = RES / "task3"
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for i, sd in enumerate((6304, 6305)):
        for m, c in (("off_policy", "C0"), ("on_policy", "C1")):
            f = T3 / "distill" / f"{m}_s{sd}" / "train_log.json"
            if not f.exists():
                continue
            u = jload(f)["updates"]
            x = np.array([e["scored_tokens_cum"] for e in u])
            y = np.array([e["mean_kl"] for e in u])
            k = 10
            ma = np.convolve(y, np.ones(k) / k, mode="valid")
            ax[i].plot(x, y, color=c, alpha=0.2, lw=0.8)
            ax[i].plot(x[k - 1:], ma, color=c, lw=2, label=f"{m} (10-update moving avg.)")
        ax[i].set_title(f"seed {sd}", fontsize=9); ax[i].set_xlabel("teacher-scored response tokens")
        ax[0].set_ylabel("mean forward KL per supervised token"); ax[i].legend(fontsize=7)
    fig.suptitle("Distillation loss (off-policy: teacher prefixes; on-policy: the student's own current prefixes - not directly comparable)", fontsize=8)
    fig.tight_layout(); fig.savefig(T3 / "figures" / "kd_curves.png", dpi=160); plt.close(fig)
    say("\n[4] Figures regenerated: task1 quant_quality_vs_bytes, calibration_vs_heldout; task2B seed_level_accuracy_K16 (new); "
        "task2C kv_breakdowns; task3 kd_curves, speedup_projected_vs_measured")


if __name__ == "__main__":
    for f in (fix_short_form, fix_cost_model, fix_b3, fix_figures):
        try:
            f()
        except Exception as e:  # keep going so one missing file does not block the other fixes
            import traceback

            traceback.print_exc()
            say(f"!! {f.__name__} failed: {e}")
    (RES / "FIXES_APPLIED.md").write_text(
        "# Post-hoc analysis fixes\n\nProduced by `scripts/post_fixes.py` from saved result files only (no model re-runs).\n\n"
        + (__doc__ or "") + "\n\n## Output of the last run\n\n```\n" + "\n".join(log) + "\n```\n")
    print("\nWrote", RES / "FIXES_APPLIED.md")
