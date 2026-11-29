"""Task 2 analysis helpers (Part B MQAR; Part C KV analysis lives in t2_kv_analysis)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .common import bootstrap_mean_diff, load_json, log, save_json

REGIMES = ("near", "far", "mixed")
BINS = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def analyze_partB(out: Path, runs, seeds):
    res = {}
    for name, op, K, reg, part in runs:
        rs = [load_json(out / "runs" / f"{name}_s{s}" / "final.json") for s in seeds if (out / "runs" / f"{name}_s{s}" / "final.json").exists()]
        if rs:
            res[name] = rs
    # ---- accuracy table (mean +- sd over seeds) on every test cell
    rows = []
    for name, rs in res.items():
        r0 = rs[0]
        for K in (4, 8, 16):
            row = {"run": name, "op": r0["op"], "K_train": r0["K_train"], "regime_train": r0["regime_train"], "K_eval": K, "n_seeds": len(rs)}
            for reg in REGIMES:
                v = [r["test"][f"K{K}_{reg}"]["acc"] for r in rs]
                row[f"{reg}_acc_mean"], row[f"{reg}_acc_sd"] = float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0)
            for b in BINS:
                key = f"K{K}_dist{b}"
                v = [r["test"][key]["acc"] for r in rs if key in r["test"]]
                row[f"dist{b}_acc_mean"] = float(np.mean(v)) if v else None
            if "test_with_window64_mask_at_test_only" in r0:
                for reg in REGIMES:
                    v = [r["test_with_window64_mask_at_test_only"][f"K{K}_{reg}"]["acc"] for r in rs]
                    row[f"testmaskW64_{reg}_acc_mean"] = float(np.mean(v))
            row["train_ms_per_update"] = float(np.mean([r["train_ms_per_update"] for r in rs]))
            row["n_params"] = r0["n_params"]
            row["final_train_loss_mean"] = float(np.mean([r["train_curve"][-1]["loss"] for r in rs]))
            rows.append(row)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "accuracy_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    save_json(out / "accuracy_table.json", rows)
    baselines = {"label_space_chance": 1 / 64, "random_choice_among_present_values": {f"K{K}": 1 / K for K in (4, 8, 16)}}
    save_json(out / "chance_baselines.json", baselines)
    # ---- B3 comparison: paired over (seed, query) on the identical test set
    comp = {}

    def pq(name, s):
        return np.load(out / "runs" / f"{name}_s{s}" / "test_per_query.npz")

    for a, b in (("hybrid_K16_mixed", "linear_K16_mixed"), ("hybrid_K16_mixed", "window64_K16_mixed"), ("hybrid_K16_mixed", "dense_K16_mixed"),
                 ("linear_K16_mixed", "dense_K16_mixed"), ("window64_K16_mixed", "dense_K16_mixed")):
        if a in res and b in res:
            for sel_name, sel in (("K16_far", lambda d, K: (K == 16) & (d >= 128)), ("K16_near", lambda d, K: (K == 16) & (d < 64)),
                                  ("K16_all", lambda d, K: K == 16)):
                xa, xb = [], []
                for s in seeds:
                    pa, pb = pq(a, s), pq(b, s)
                    m = sel(pa["distance"], pa["K"])
                    xa.append(pa["correct"][m]); xb.append(pb["correct"][m])
                comp[f"{a} - {b} [{sel_name}]"] = bootstrap_mean_diff(np.concatenate(xa).astype(float), np.concatenate(xb).astype(float), n_boot=2000)
                comp[f"{a} - {b} [{sel_name}]"]["per_seed_diff"] = [float(x.mean() - y.mean()) for x, y in zip(xa, xb)]
    save_json(out / "b3_paired_comparisons.json", {"note": "paired bootstrap over (seed, test query) units; per-seed differences also listed", **comp})
    try:
        plt = _plt()
    except ImportError:
        return
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    # ---- learning curves
    n = len(res)
    cols = 4
    fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(16, 3 * ((n + cols - 1) // cols)), squeeze=False)
    for ax, (name, rs) in zip(axs.flat, res.items()):
        for r in rs:
            u = [c["update"] for c in r["train_curve"]]
            ax.plot(u, [c["loss"] for c in r["train_curve"]], lw=0.8, label=f"s{r['seed']} train loss")
            ax2 = ax.twinx()
            ax2.plot([c["update"] for c in r["dev_curve"]], [c["dev_overall_acc"] for c in r["dev_curve"]], "o--", ms=3)
            ax2.set_ylim(0, 1)
        ax.set_title(name, fontsize=8); ax.set_xlabel("update"); ax.set_ylabel("train CE (query positions)")
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Learning curves (lines: train loss per seed; dashed markers: dev accuracy, right axis, all K x regimes)")
    fig.tight_layout(); fig.savefig(fig_dir / "learning_curves.png", dpi=140); plt.close(fig)
    # ---- distance x load heatmaps
    fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(16, 2.6 * ((n + cols - 1) // cols)), squeeze=False)
    for ax, (name, rs) in zip(axs.flat, res.items()):
        Mx = np.array([[np.mean([r["test"].get(f"K{K}_dist{b}", {"acc": np.nan})["acc"] for r in rs]) for b in BINS] for K in (4, 8, 16)])
        im = ax.imshow(Mx, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(3):
            for j in range(4):
                if np.isfinite(Mx[i, j]):
                    ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if Mx[i, j] < 0.6 else "k")
        ax.set_xticks(range(4)); ax.set_xticklabels(BINS, fontsize=6); ax.set_yticks(range(3))
        ax.set_yticklabels([f"K={K}{' (trained)' if K == rs[0]['K_train'] else ''}" for K in (4, 8, 16)], fontsize=6)
        ax.set_title(f"{name}", fontsize=8)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Test accuracy by source-query distance (cols) and number of pairs K (rows); mean over seeds; all test regimes pooled")
    fig.tight_layout(); fig.savefig(fig_dir / "distance_load_heatmaps.png", dpi=140); plt.close(fig)
    log("task2 part B analysis written")
