"""Task 2C analysis: matched-budget table, breakdowns, paired bootstrap, systems table, aligned generations."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .common import bootstrap_mean_diff, load_json, log, read_jsonl, save_json

METRICS = ["correct", "answer_nll", "k_rel_sq_err", "v_rel_sq_err", "kl_post_prefill", "kl_teacher_forced_mean", "evidence_retained_fraction", "bytes",
           "fraction_of_fp16_bytes", "compress_s", "suffix_prefill_s", "decode_s", "peak_alloc_bytes", "total_live_cache_bytes_end"]


def _agg(rows, pol, filt=lambda r: True):
    sub = [r for r in rows if filt(r)]
    out = {"n": len(sub)}
    for m in METRICS:
        v = [r[pol].get(m) for r in sub if r[pol].get(m) is not None]
        if v:
            out[m] = float(np.mean(v))
    if pol != "fp16_full":
        refc = [r for r in sub if r["fp16_full"]["correct"]]
        out["acc_conditional_on_ref_correct"] = float(np.mean([r[pol]["correct"] for r in refc])) if refc else None
        out["n_ref_correct"] = len(refc)
    return out


def analyze_partC(out: Path, policies, aligned_ids):
    rows = read_jsonl(out / "per_prompt.jsonl")
    if not rows:
        return
    pols = ["fp16_full"] + policies
    main = {p: _agg(rows, p) for p in pols}
    main["_shared"] = {"context_prefill_s": float(np.mean([r["context_prefill_s"] for r in rows])),
                       "question_scoring_s": float(np.mean([r["question_scoring_s"] for r in rows])),
                       "prefill_peak_alloc_bytes": float(np.mean([r["prefill_peak_alloc_bytes"] or 0 for r in rows])),
                       "budget_bytes_mean": float(np.mean([r["budget_bytes"] for r in rows])),
                       "all_within_budget": all(r[p]["within_budget"] for r in rows for p in policies),
                       "n_prompts": len(rows), "L_context_range": [min(r["L_context"] for r in rows), max(r["L_context"] for r in rows)]}
    save_json(out / "matched_budget_table.json", main)
    with open(out / "matched_budget_table.csv", "w", newline="") as f:
        keys = ["policy", "n"] + METRICS + ["acc_conditional_on_ref_correct", "n_ref_correct"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for p in pols:
            w.writerow({"policy": p, **main[p]})
    # breakdowns
    br = {}
    for fac, vals in (("target_tokens", (2048, 4096)), ("position", ("start", "middle", "end")), ("distractors", (0, 2, 8))):
        for v in vals:
            br[f"{fac}={v}"] = {p: _agg(rows, p, lambda r, fac=fac, v=v: r[fac] == v) for p in pols}
    cells = {}
    for L in (2048, 4096):
        for pos in ("start", "middle", "end"):
            for d in (0, 2, 8):
                cells[f"{L}/{pos}/{d}"] = {p: float(np.mean([r[p]["correct"] for r in rows if (r["target_tokens"], r["position"], r["distractors"]) == (L, pos, d)] or [np.nan])) for p in pols}
    save_json(out / "breakdowns.json", {"factor_breakdowns": br, "cell_accuracy_descriptive_n10": cells})
    # paired bootstrap over prompts
    pairs = [(p, "fp16_full") for p in policies] + [("evict_question", "evict_sink_recent"), ("int4_channelK_tokenV", "int4_tokenwise"),
                                                     ("hybrid_q_int2", "evict_question"), ("hybrid_q_int2", "int4_channelK_tokenV")]
    bs = {}
    for a, b in pairs:
        for m in ("correct", "answer_nll"):
            bs[f"{a} - {b} [{m}]"] = bootstrap_mean_diff([r[a][m] for r in rows], [r[b][m] for r in rows], n_boot=10000)
        if a in ("evict_question", "hybrid_q_int2") and b in ("evict_sink_recent", "evict_question"):
            bs[f"{a} - {b} [evidence_retained_fraction]"] = bootstrap_mean_diff([r[a]["evidence_retained_fraction"] for r in rows],
                                                                               [r[b]["evidence_retained_fraction"] for r in rows], n_boot=10000)
    save_json(out / "paired_bootstrap.json", {"unit": "prompt (n=180), 10,000 resamples; accuracy diff as fraction", **bs})
    # reconstruction errors are not stored per prompt; report budget realisation stats
    real = {p: {"fraction_of_fp16_bytes_min": float(min(r[p]["fraction_of_fp16_bytes"] for r in rows)),
                "fraction_of_fp16_bytes_max": float(max(r[p]["fraction_of_fp16_bytes"] for r in rows))} for p in policies}
    save_json(out / "budget_realisation.json", real)
    # aligned generations
    al = []
    for r in rows:
        if r["id"] in aligned_ids:
            f = out / "selections" / f"{r['id']}.npz"
            sel = dict(np.load(f)) if f.exists() else {}
            al.append({"id": r["id"], "code": r["code"], "evidence_token_positions": sel.get("evidence", np.array([])).tolist(),
                       "L_context": r["L_context"],
                       "policies": {p: {"text": r[p]["text"], "correct": r[p]["correct"], "evidence_retained_fraction": r[p].get("evidence_retained_fraction"),
                                        "n_fp16_positions": r[p]["fp16_positions"],
                                        "fp16_selection_first_200": sel[p][:200].tolist() if p in sel else None} for p in pols}})
    save_json(out / "aligned_generations.json", {"selection": "fixed IDs chosen before evaluation", "cases": al})
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        (out / "figures").mkdir(exist_ok=True)
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
        for i, (fac, vals) in enumerate((("target_tokens", (2048, 4096)), ("position", ("start", "middle", "end")), ("distractors", (0, 2, 8)))):
            x = np.arange(len(vals))
            w = 0.8 / len(pols)
            for j, p in enumerate(pols):
                ax[i].bar(x + j * w, [br[f"{fac}={v}"][p].get("correct", np.nan) for v in vals], w, label=p)
            ax[i].set_xticks(x + 0.4 - w / 2); ax[i].set_xticklabels([str(v) for v in vals]); ax[i].set_xlabel(fac)
            ax[i].set_ylabel("exact-match accuracy"); ax[i].set_ylim(0, 1.05)
        ax[0].legend(fontsize=6)
        fig.suptitle("KV retrieval accuracy at the matched INT4 byte budget (n=60-90 prompts per bar)")
        fig.tight_layout(); fig.savefig(out / "figures" / "kv_breakdowns.png", dpi=150); plt.close(fig)
        for r in rows:
            if r["id"] == aligned_ids[0]:
                sel = dict(np.load(out / "selections" / f"{r['id']}.npz"))
                fig, ax = plt.subplots(figsize=(12, 2.4))
                L = r["L_context"]
                for j, p in enumerate(["evict_sink_recent", "evict_question", "hybrid_q_int2"]):
                    m = np.zeros(L)
                    m[sel[p]] = 1
                    ax.imshow(m[None], extent=[0, L, j, j + 0.8], aspect="auto", cmap="Greys", vmin=0, vmax=1)
                ev = sel["evidence"]
                ax.axvspan(ev.min(), ev.max() + 1, color="red", alpha=0.3, label="gold evidence")
                ax.set_yticks([0.4, 1.4, 2.4]); ax.set_yticklabels(["sink+recent", "question-aware", "hybrid FP16 set"])
                ax.set_ylim(0, 3); ax.set_xlabel("context token position"); ax.legend(); ax.set_title(f"FP16 token-selection masks: {r['id']}")
                fig.tight_layout(); fig.savefig(out / "figures" / "selection_masks.png", dpi=150); plt.close(fig)
    except Exception as e:  # pragma: no cover
        log("plotting failed:", e)
    log("task2 part C analysis written")
