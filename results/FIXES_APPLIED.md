# Post-hoc analysis fixes

Produced by `scripts/post_fixes.py` from saved result files only (no model re-runs).

Post-hoc analysis fixes (CPU only; no model is run, only saved result files are read).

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


## Output of the last run

```

[1] Task 3 short-form accuracy re-scored (contains-answer); exact match kept as format_exact_rate
    target_reference   short_familiar  accuracy 0.950  (old exact-match 0.350)
    target_reference   short_shifted   accuracy 0.933  (old exact-match 0.667)
    original           short_familiar  accuracy 0.800  (old exact-match 0.333)
    original           short_shifted   accuracy 0.950  (old exact-match 0.833)
    off_policy_s6304   short_familiar  accuracy 0.983  (old exact-match 0.350)
    off_policy_s6304   short_shifted   accuracy 0.967  (old exact-match 0.900)
    on_policy_s6304    short_familiar  accuracy 0.983  (old exact-match 0.350)
    on_policy_s6304    short_shifted   accuracy 0.917  (old exact-match 0.817)
    off_policy_s6305   short_familiar  accuracy 0.983  (old exact-match 0.350)
    off_policy_s6305   short_shifted   accuracy 0.983  (old exact-match 0.917)
    on_policy_s6305    short_familiar  accuracy 0.983  (old exact-match 0.350)
    on_policy_s6305    short_shifted   accuracy 0.883  (old exact-match 0.767)

[2] Task 3 cost model recomputed (primary EOS-aware benchmark)
    original          g=2  c=0.90 v=1.19 alpha=0.859  projected 0.87  measured 0.81 (decode-only 0.83)  break-even alpha 0.995
    original          g=4  c=0.87 v=1.20 alpha=0.865  projected 0.82  measured 0.78 (decode-only 0.81)  break-even alpha 0.966
    off_policy_s6304  g=2  c=0.90 v=1.19 alpha=0.878  projected 0.88  measured 0.81 (decode-only 0.84)  break-even alpha none (<=1 impossible)
    off_policy_s6304  g=4  c=0.87 v=1.19 alpha=0.874  projected 0.83  measured 0.80 (decode-only 0.83)  break-even alpha 0.965
    on_policy_s6304   g=2  c=0.91 v=1.20 alpha=0.869  projected 0.87  measured 0.81 (decode-only 0.84)  break-even alpha none (<=1 impossible)
    on_policy_s6304   g=4  c=0.86 v=1.20 alpha=0.875  projected 0.84  measured 0.80 (decode-only 0.83)  break-even alpha 0.964
    off_policy_s6305  g=2  c=0.91 v=1.20 alpha=0.866  projected 0.86  measured 0.80 (decode-only 0.83)  break-even alpha none (<=1 impossible)
    off_policy_s6305  g=4  c=0.87 v=1.20 alpha=0.880  projected 0.84  measured 0.80 (decode-only 0.84)  break-even alpha 0.966
    on_policy_s6305   g=2  c=0.91 v=1.19 alpha=0.875  projected 0.88  measured 0.81 (decode-only 0.84)  break-even alpha none (<=1 impossible)
    on_policy_s6305   g=4  c=0.86 v=1.19 alpha=0.875  projected 0.84  measured 0.79 (decode-only 0.82)  break-even alpha 0.963

[3] Task 2B seed-level comparisons (n=3 seeds; per-seed differences in accuracy points)
    hybrid_K16_mixed - linear_K16_mixed [K16_all]           mean   +0.0  per-seed [0.0, 0.0, 0.0]
    hybrid_K16_mixed - window64_K16_mixed [K16_all]         mean   +2.2  per-seed [2.2, 2.1, 2.3]
    hybrid_K16_mixed - dense_K16_mixed [K16_all]            mean  -31.2  per-seed [-0.3, -93.6, 0.2]
    linear_K16_mixed - dense_K16_mixed [K16_all]            mean  -31.3  per-seed [-0.3, -93.6, 0.1]
    window64_K16_mixed - dense_K16_mixed [K16_all]          mean  -33.4  per-seed [-2.5, -95.7, -2.1]

[4] Figures regenerated: task1 quant_quality_vs_bytes, calibration_vs_heldout; task2B seed_level_accuracy_K16 (new); task2C kv_breakdowns; task3 kd_curves, speedup_projected_vs_measured
```
