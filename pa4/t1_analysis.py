"""Task 1 analysis: summary table, paired bootstrap CIs, figures and qualitative HellaSwag cases."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from .common import bootstrap_mean_diff, bootstrap_ppl_diff, load_json, log, save_json
from .t1_compress import PROJ_NAMES

ORDER = ["fp16", "P1_magnitude_s25", "P1_magnitude_s50", "P1_magnitude_s75", "P2_wanda_s25", "P2_wanda_s50", "P2_wanda_s75",
         "P2_wanda_2of4", "P3_s50", "P3_s75", "Q1_b8", "Q1_b4", "Q1_b3", "Q2_b8", "Q2_b4", "Q2_b3", "Q3_int4budget", "Q3_int3budget"]


def _load(cond_dir: Path) -> Dict[str, dict]:
    out = {}
    for n in ORDER:
        f = cond_dir / f"{n}.json"
        if f.exists():
            out[n] = load_json(f)
    return out


def _hs_subset(ev, n=512):
    return [p for p in ev["hellaswag"]["per_example"] if p["order"] < n]


def summary_rows(C: Dict[str, dict]) -> List[dict]:
    base = C["fp16"]["eval"]
    rows = []
    for n, c in C.items():
        ev, res = c["eval"], c["resources"]
        st = res.get("storage_quantized") or res.get("storage_sparse_bitmask_fp16") or res["storage_dense_fp16"]
        rep = c.get("compression_report") or {}
        per = rep.get("per_unit", rep) if isinstance(rep, dict) else {}
        rel = [v["rel_err"] for v in per.values() if isinstance(v, dict) and "rel_err" in v]
        diag = _hs_subset(ev)
        bdiag = _hs_subset(base)
        r = {"condition": n, "kind": c["kind"],
             "eligible_zero_fraction": res["weight_stats"]["eligible_zero_fraction"],
             "nominal_bits": st.get("nominal_bits_per_eligible_weight", st.get("bits_per_eligible_weight")),
             "bits_incl_metadata": st.get("bits_per_eligible_weight_incl_metadata", st.get("bits_per_eligible_weight")),
             "storage_total_MB": st["total_bytes"] / 2**20, "storage_eligible_MB": st["eligible_bytes"] / 2**20,
             "storage_repr": st["representation"], "dense_fp16_total_MB": res["storage_dense_fp16"]["total_bytes"] / 2**20,
             "wikitext2_ppl": ev["wikitext2"]["ppl"], "wikitext2_nll": ev["wikitext2"]["mean_nll"], "wikitext2_N": ev["wikitext2"]["N_scored_tokens"],
             "c4val_ppl": ev["c4val"]["ppl"], "c4val_nll": ev["c4val"]["mean_nll"], "c4val_N": ev["c4val"]["N_scored_tokens"],
             "d_wikitext2_ppl": ev["wikitext2"]["ppl"] - base["wikitext2"]["ppl"], "d_c4val_ppl": ev["c4val"]["ppl"] - base["c4val"]["ppl"],
             "hs_subset": ev["hellaswag"]["subset"], "hs_acc": ev["hellaswag"]["acc"], "hs_acc_norm": ev["hellaswag"]["acc_norm"],
             "hs512_acc": float(np.mean([p["correct"] for p in diag])), "hs512_acc_norm": float(np.mean([p["correct_norm"] for p in diag])),
             "d_hs512_acc_norm_pts": 100 * (np.mean([p["correct_norm"] for p in diag]) - np.mean([p["correct_norm"] for p in bdiag])),
             "calib_nll": ev["calibration_nll"]["mean_nll"], "dev_ppl": ev["dev_ppl"],
             "mean_rel_layer_err": float(np.mean(rel)) if rel else 0.0,
             "compression_time_s": c["compression_time_s"],
             "prefill512_ms": 1000 * res["latency"]["prefill_512"]["mean"], "prefill2048_ms": 1000 * res["latency"]["prefill_2048"]["mean"],
             "decode64_ms_per_tok": res["latency"]["decode_64"]["ms_per_token"],
             "peak_alloc_prefill2048_GB": res["latency"]["prefill_2048"].get("peak_allocated_bytes", float("nan")) / 2**30}
        rows.append(r)
    return rows


def paired_tests(C: Dict[str, dict]) -> Dict:
    pairs = [("P3_s50", "P2_wanda_s50"), ("P3_s75", "P2_wanda_s75"), ("Q3_int4budget", "Q2_b4"), ("Q3_int3budget", "Q2_b3"),
             ("P2_wanda_s50", "P1_magnitude_s50"), ("P2_wanda_s75", "P1_magnitude_s75"), ("Q2_b4", "Q1_b4"), ("Q2_b3", "Q1_b3"),
             ("P2_wanda_2of4", "P2_wanda_s50")]
    pairs += [(n, "fp16") for n in C if n != "fp16"]
    out = {}
    for a, b in pairs:
        if a not in C or b not in C:
            continue
        ea, eb = C[a]["eval"], C[b]["eval"]
        r = {}
        for s in ("wikitext2", "c4val"):
            r[s] = bootstrap_ppl_diff(ea[s]["per_window_nll"], ea[s]["per_window_ntok"], eb[s]["per_window_nll"], eb[s]["per_window_ntok"])
        oa = {p["order"]: p for p in ea["hellaswag"]["per_example"]}
        ob = {p["order"]: p for p in eb["hellaswag"]["per_example"]}
        common = sorted(set(oa) & set(ob))
        for key in ("correct", "correct_norm"):
            r[f"hellaswag_{key}"] = bootstrap_mean_diff([oa[i][key] for i in common], [ob[i][key] for i in common])
            r[f"hellaswag_{key}"]["n_examples"] = len(common)
            r[f"hellaswag_{key}"]["unit"] = "fraction (x100 = percentage points)"
        out[f"{a} - {b}"] = r
    return out


def figures(C, out: Path, probe=None):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    rows = {r["condition"]: r for r in summary_rows(C)}
    base = rows["fp16"]
    # ---- pruning: quality vs achieved sparsity
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for tag, lab, mk in (("P1_magnitude", "P1 magnitude", "o-"), ("P2_wanda", "P2 Wanda", "s-")):
        xs = [rows[f"{tag}_s{s}"]["eligible_zero_fraction"] for s in (25, 50, 75) if f"{tag}_s{s}" in rows]
        for i, suite in enumerate(("wikitext2_ppl", "c4val_ppl")):
            ys = [rows[f"{tag}_s{s}"][suite] for s in (25, 50, 75) if f"{tag}_s{s}" in rows]
            ax[i].plot(xs, ys, mk, label=lab)
    for n, mk in (("P3_s50", "D"), ("P3_s75", "D"), ("P2_wanda_2of4", "^")):
        if n in rows:
            for i, suite in enumerate(("wikitext2_ppl", "c4val_ppl")):
                ax[i].plot(rows[n]["eligible_zero_fraction"], rows[n][suite], mk, color="C2" if "P3" in n else "C3",
                           label=("P3 nonuniform" if n == "P3_s50" else ("2:4 Wanda" if "2of4" in n else None)))
    for i, (suite, t) in enumerate((("wikitext2_ppl", "WikiText-2 (N=50,000 tokens)"), ("c4val_ppl", "C4 val (N=50,000 tokens)"))):
        ax[i].axhline(base[suite], color="k", ls=":", label="FP16")
        ax[i].set_yscale("log"); ax[i].set_xlabel("achieved eligible-weight sparsity"); ax[i].set_ylabel("perplexity (log)"); ax[i].set_title(t)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "pruning_quality_vs_sparsity.png", dpi=160); plt.close(fig)
    # ---- quantization: quality vs packed bytes
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for tag, lab, mk in (("Q1", "Q1 RTN", "o-"), ("Q2", "Q2 AWQ-style", "s-")):
        ks = [f"{tag}_b{b}" for b in (3, 4, 8) if f"{tag}_b{b}" in rows]
        for i, suite in enumerate(("wikitext2_ppl", "c4val_ppl")):
            ax[i].plot([rows[k]["storage_total_MB"] for k in ks], [rows[k][suite] for k in ks], mk, label=lab)
    for n in ("Q3_int4budget", "Q3_int3budget"):
        if n in rows:
            for i, suite in enumerate(("wikitext2_ppl", "c4val_ppl")):
                ax[i].plot(rows[n]["storage_total_MB"], rows[n][suite], "D", color="C2", label="Q3 mixed" if "int4" in n else None)
    for i, suite in enumerate(("wikitext2_ppl", "c4val_ppl")):
        ax[i].plot(base["storage_total_MB"], base[suite], "k*", label="FP16")
        ax[i].set_yscale("log"); ax[i].set_xlabel("total packed model bytes incl. metadata + FP16 excluded params (MiB)")
        ax[i].set_ylabel("perplexity (log)")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "quant_quality_vs_bytes.png", dpi=160); plt.close(fig)
    # ---- calibration criterion vs held-out
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, r in rows.items():
        ax[0].scatter(r["calib_nll"], math.log(r["wikitext2_ppl"]), c="C0" if r["kind"] == "prune" else ("C1" if r["kind"] == "quant" else "k"))
        ax[0].annotate(n.replace("_budget", ""), (r["calib_nll"], math.log(r["wikitext2_ppl"])), fontsize=5)
        ax[1].scatter(math.log(r["dev_ppl"]), math.log(r["c4val_ppl"]), c="C0" if r["kind"] == "prune" else ("C1" if r["kind"] == "quant" else "k"))
    ax[0].set_xlabel("calibration NLL (128x511 C4-train tokens)"); ax[0].set_ylabel("WikiText-2 mean NLL")
    ax[1].set_xlabel("dev log-PPL (32x511 C4-train)"); ax[1].set_ylabel("C4-val mean NLL")
    fig.tight_layout(); fig.savefig(fig_dir / "calibration_vs_heldout.png", dpi=160); plt.close(fig)
    # ---- sensitivity visualizations + maps
    if probe is not None:
        L = len(probe["blocks"])
        blocks = sorted(probe["blocks"])
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
        ax[0].bar(range(L), [probe["blocks"][b]["owl_outlier_ratio_M5"] for b in blocks])
        ax[0].set_xlabel("block"); ax[0].set_ylabel("OWL outlier ratio (M=5)"); ax[0].set_title("P3 design A sensitivity (block)")
        H = np.array([[math.log10(probe["units"][f"{b}.{n}"]["prune"]["0.5"]["wanda_rel_err"]) for n in PROJ_NAMES] for b in blocks])
        im = ax[1].imshow(H.T, aspect="auto", cmap="viridis"); ax[1].set_yticks(range(7)); ax[1].set_yticklabels(PROJ_NAMES, fontsize=7)
        ax[1].set_xlabel("block"); ax[1].set_title("P3 design B: log10 isolated Wanda-50% rel. err"); fig.colorbar(im, ax=ax[1])
        Q = np.array([[math.log10(probe["units"][f"{b}.{n}"]["quant"]["3"]["rel_err"]) for n in PROJ_NAMES] for b in blocks])
        im = ax[2].imshow(Q.T, aspect="auto", cmap="magma"); ax[2].set_yticks(range(7)); ax[2].set_yticklabels(PROJ_NAMES, fontsize=7)
        ax[2].set_xlabel("block"); ax[2].set_title("Q3 sensitivity: log10 AWQ-INT3 rel. err"); fig.colorbar(im, ax=ax[2])
        fig.tight_layout(); fig.savefig(fig_dir / "sensitivity_maps.png", dpi=160); plt.close(fig)
        # RQ1: magnitude vs Wanda agreement across sparsity and component
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        for n in PROJ_NAMES:
            ax[0].plot([0.25, 0.5, 0.75], [np.mean([probe["units"][f"{b}.{n}"]["prune"][str(s)]["jaccard_mag_wanda"] for b in blocks]) for s in (0.25, 0.5, 0.75)], "o-", label=n)
            ax[1].plot(range(L), [probe["units"][f"{b}.{n}"]["prune"]["0.5"]["magnitude_rel_err"] / probe["units"][f"{b}.{n}"]["prune"]["0.5"]["wanda_rel_err"] for b in blocks], label=n)
        ax[0].set_xlabel("sparsity"); ax[0].set_ylabel("Jaccard(pruned sets: magnitude, Wanda)"); ax[0].legend(fontsize=6)
        ax[1].set_yscale("log"); ax[1].set_xlabel("block"); ax[1].set_ylabel("isolated rel. err ratio magnitude/Wanda (50%)")
        fig.tight_layout(); fig.savefig(fig_dir / "rq1_magnitude_vs_wanda.png", dpi=160); plt.close(fig)
    for f, title, key in (("p3_allocation_s50.json", "P3 sparsity map (50%)", "s_final"), ("p3_allocation_s75.json", "P3 sparsity map (75%)", "s_final"),
                          ("q3_allocation_int4.json", "Q3 bit map (INT4 budget)", "bits"), ("q3_allocation_int3.json", "Q3 bit map (INT3 budget)", "bits")):
        p = out / f
        if not p.exists():
            continue
        a = load_json(p)[key]
        blocks = sorted({u.split(".")[0] for u in a})
        Mx = np.array([[a[f"{b}.{n}"] for n in PROJ_NAMES] for b in blocks], float)
        fig, ax = plt.subplots(figsize=(8, 2.6))
        im = ax.imshow(Mx.T, aspect="auto", cmap="coolwarm")
        ax.set_yticks(range(7)); ax.set_yticklabels(PROJ_NAMES, fontsize=7); ax.set_xlabel("block"); ax.set_title(title)
        fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(fig_dir / f.replace(".json", ".png"), dpi=160); plt.close(fig)


def qualitative(C, out: Path, n_fixed: int = 8, n_flip: int = 6):
    """Fixed selection rule: diagnostic orders 0..n_fixed-1, plus the first n_flip diagnostic examples (by order)
    where FP16 is correct (acc_norm) and Q2-INT3 or P2-Wanda-75% is wrong (failure cases)."""
    from .t1_eval import load_hellaswag

    hs = {e["order"]: e for e in load_hellaswag()}
    per = {n: {p["order"]: p for p in c["eval"]["hellaswag"]["per_example"]} for n, c in C.items()}
    sel = list(range(n_fixed))
    flips = []
    for o in range(512):
        if o in sel:
            continue
        if per["fp16"][o]["correct_norm"] and any(k in per and not per[k][o]["correct_norm"] for k in ("Q2_b3", "P2_wanda_s75")):
            flips.append(o)
        if len(flips) >= n_flip:
            break
    rows = []
    for o in sel + flips:
        e = hs[o]
        rows.append({"order": o, "selection": "fixed" if o in sel else "fp16-correct/compressed-wrong (first by order)",
                     "query": e["query"], "choices": e["choices"], "gold": e["gold"],
                     "scores": {n: {"ll": per[n][o]["ll"], "pred_norm": per[n][o]["pred_norm"]} for n in per if o in per[n]}})
    save_json(out / "qualitative_hellaswag.json", {"rule": qualitative.__doc__, "cases": rows})


def run_analysis(out: Path):
    C = _load(out / "conditions")
    if "fp16" not in C:
        raise RuntimeError("baseline missing")
    rows = summary_rows(C)
    with open(out / "summary_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_json(out / "summary_table.json", rows)
    save_json(out / "paired_bootstrap.json", paired_tests(C))
    probe = load_json(out / "sensitivity_probe.json") if (out / "sensitivity_probe.json").exists() else None
    figures(C, out, probe)
    qualitative(C, out)
    # matched-budget checks
    checks = {}
    for a, b in (("P3_s50", "P2_wanda_s50"), ("P3_s75", "P2_wanda_s75")):
        if a in C and b in C:
            za = sum(v["zeros"] for v in C[a]["per_unit_zeros"].values())
            zb = sum(v["zeros"] for v in C[b]["per_unit_zeros"].values())
            checks[f"{a} vs {b} zeroed eligible weights"] = {"a": za, "b": zb, "equal": za == zb}
    for a, b in (("Q3_int4budget", "Q2_b4"), ("Q3_int3budget", "Q2_b3")):
        if a in C and b in C:
            ba = C[a]["resources"]["storage_quantized"]["total_bytes"]
            bb = C[b]["resources"]["storage_quantized"]["total_bytes"]
            checks[f"{a} vs {b} total packed bytes"] = {"a": ba, "b": bb, "a_le_b": ba <= bb}
    save_json(out / "matched_budget_checks.json", checks)
    # theoretical vs measured savings
    base = [r for r in rows if r["condition"] == "fp16"][0]
    tvm = [{"condition": r["condition"], "storage_ratio_vs_fp16": r["storage_total_MB"] / base["storage_total_MB"],
            "theoretical_dense_flop_ratio_if_sparse_kernel": 1 - r["eligible_zero_fraction"],
            "measured_prefill2048_ratio": r["prefill2048_ms"] / base["prefill2048_ms"],
            "measured_decode_ratio": r["decode64_ms_per_tok"] / base["decode64_ms_per_tok"],
            "measured_peak_mem_ratio": r["peak_alloc_prefill2048_GB"] / base["peak_alloc_prefill2048_GB"]} for r in rows]
    save_json(out / "theoretical_vs_measured.json", tvm)
    log("task1 analysis written:", out)
