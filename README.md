# EE-5102/CS-6304 — Programming Assignment 4: Efficient LLM Inference

Code for the three tasks of PA4:

1. **Task 1 — Model compression** of `Qwen/Qwen2.5-1.5B` (base): magnitude / Wanda / non-uniform (OWL-style) pruning,
   RTN / AWQ-style / mixed-precision group-wise weight quantization, 2:4 diagnostic, resource accounting.
2. **Task 2 — Attention and context memory**: exact dense / tiled online-softmax / SDPA attention (A), MQAR training of
   dense / sliding-window / linear / dilated / hybrid Transformers (B), KV-cache eviction / quantization / hybrid
   compression of `Qwen/Qwen2.5-1.5B-Instruct` at a matched INT4 byte budget (C).
3. **Task 3 — Draft distillation for exact speculative decoding**: exact speculative sampler (+ chi-square tests),
   off-/on-policy forward-KL LoRA distillation of `Qwen2.5-0.5B-Instruct` against `Qwen2.5-1.5B-Instruct`,
   common-prefix alignment metrics, measured speculative execution, cost model and break-even analysis.

Everything is driven by `notebooks/PA4_colab.ipynb` (Google Colab), which calls the stage scripts below.
Every number in the report is read from a machine-readable file under `results/` (or `$PA4_RESULTS`).

## Repository layout

```
pa4/                    library code
  common.py             paths, seeding, JSON IO, CUDA timing, peak memory, paired bootstrap, device guard
  hf.py                 model/tokenizer loading pinned to the revisions recorded by the course data script
  t1_eval.py            windowed perplexity + lm-eval-harness-style HellaSwag scoring
  t1_compress.py        eligible projections, layer-wise calibration pipeline, pruning masks, group quantizer,
                        bit-packing, AWQ-style scale search + folding, Gram-matrix layer-output errors
  t1_methods.py         P1/P2/P3, Q1/Q2/Q3, sensitivity probe, allocation rules (OWL map, exact budgets, greedy bits)
  t1_resources.py       storage representations (dense, bitmask sparse, packed quantized) + measured latency/memory
  t1_analysis.py        tables, paired bootstrap CIs, figures, qualitative cases
  t2_attention.py       dense / tiled (autograd) / tiled (recompute backward) / SDPA attention
  t2_mqar.py            MQAR models, operators, chunked causal linear attention, evaluation, theoretical costs
  t2_kv.py              prompt/evidence mapping, cache editing, question-aware scores, eviction/quant/hybrid policies,
                        KV bit-packing and byte accounting
  t2_analysis.py, t2_kv_analysis.py
  t3_spec.py            exact speculative sampler + target-only sampler on a shared LM-state interface; Markov tests
  t3_distill.py         prompt pool/schedule, batched sampler, KD loop with exact 256-token updates, LoRA merge
  t3_eval.py            prefix banks (course position rule), bank metrics, paired spec/target runs, cost model
  t3_analysis.py
scripts/                stage runners: task1.py, task2a.py, task2b.py, task2c.py, task3.py (all resumable)
tests/                  CPU unit tests + offline end-to-end smoke tests (tiny random Qwen2 models, fake tokenizer)
notebooks/PA4_colab.ipynb
```

## Setup and reproduction

```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets external/atml-pa4-datasets
pip install -r requirements.txt
(cd external/atml-pa4-datasets && python scripts/setup_data.py --public && python scripts/check_setup.py)
export PA4_DATA=$PWD/external/atml-pa4-datasets PA4_RESULTS=$PWD/results
python -m unittest discover -s tests -p "test_*.py"     # CPU unit tests (~1 min)

python scripts/task1.py --stage baseline        # then: probe, prune_uniform, p3_select, p3_final,
                                                #       quant_uniform, q3_select, q3_final, analysis
python scripts/task2a.py --stage all
python scripts/task2b.py --stage data && python scripts/task2b.py --stage train && python scripts/task2b.py --stage sweep && python scripts/task2b.py --stage analysis
python scripts/task2c.py --stage validate       # then: evaluate, systems, analysis
python scripts/task3.py  --stage checks         # then: sampler_tests, banks, teacher_pool, distill, student_banks,
                                                #       bank_metrics, costs, spec_bench, standalone, analysis
```

`data/local_source_revisions.json` (written by the course data script) pins every dataset and model commit; it is
read by `pa4/hf.py`, so all models are loaded at the recorded revision. Keep it with the results.
Each script writes `environment.json` (Python/PyTorch/CUDA/GPU/transformers versions). Latency stages record the GPU in
`timing_device.json` and refuse to mix GPU types within a task (override: `PA4_ALLOW_DEVICE_MISMATCH=1`).
Stages skip work whose output already exists (set `PA4_FORCE=1` to recompute).

**Prefix banks.** The course `setup_data.py --prefix-banks` path calls `model.generate(..., generator=...)`, which
transformers 4.57.1 rejects (`ValueError: model_kwargs ... ['generator']`). `scripts/task3.py --stage banks` therefore
regenerates the teacher and original-draft banks with our own seeded sampler, using **the course's exact
position-selection rule** (`random.Random('PA4-banks-v1:6304:<prompt_id>:<bank>')`, bins 1-16/17-32/33-64/65-192 with
8/8/16/16 positions) and record schema, plus the exact-speculative (gamma=4) bank and the four own-student banks.

## Main design decisions (fixed before any held-out evaluation)

### Task 1
* Eligible weights: q,k,v,o,gate,up,down of all 28 blocks (196 matrices); embeddings, norms, biases and the tied LM head
  are excluded and counted once in storage. Each condition restores a CPU copy of the unchanged FP16 checkpoint (checksummed).
* Calibration: the supplied 128 x 512 C4 sequences for Wanda, AWQ and every probe; P3/Q3 hyper-parameters selected
  only on the supplied 32-sequence C4 dev set (lowest dev PPL). Selection files are written with a timestamp before the
  final stages, and the selection stages never load WikiText-2, C4-validation or HellaSwag.
* Pruning: per-output-row; calibration activations propagate through already-pruned blocks (Wanda reference
  convention). Layer-output error `||WX - Ŵ X||²/||WX||²` is computed exactly from Gram matrices `X^T X`.
* **P3:** two sensitivity designs, each with lambda in {0.04, 0.08, 0.12, 0.16} (plus uniform as a reference):
  (A) OWL layer-wise outlier ratio (M=5) of the block's Wanda scores, unit = block;
  (B) log isolated Wanda layer-output error at the target sparsity, unit = projection.
  OWL-style map `s = target - (2λ·minmax(v) - mean)`, clip to [0.10, 0.85], bisection shift so the parameter-weighted
  sparsity equals the target, then integer rounding. The total zeroed eligible weights equal P1/P2 exactly.
* Quantizer (identical for Q1/Q2/Q3): asymmetric, group 128 along input columns, FP16 scale `(max-min)/(2^b-1)`,
  uint8 zero `round(-min/scale)`, round-half-even, no clipping search, no padding (d_in % 128 == 0), little-endian bit
  stream per row. Packed bytes = payload + 3 B/group + 1 B/tensor bit-width header + FP16 excluded parameters. Every
  quantized tensor is actually packed and unpacked to verify the byte count.
* **Q2 (AWQ-style):** per-channel scales `s = mean|x|^α` (normalised by `sqrt(max·min)`), α ∈ {0, 0.05, …, 0.95}
  chosen to minimise the calibration output MSE (computed exactly via the Gram matrix). Inverse scales are folded
  into input_layernorm (qkv), post_attention_layernorm (gate/up), up_proj rows (down) and v_proj rows/bias (o_proj; the
  scale is tied across GQA-repeated heads so the fold stays exact). No FP16 scale vectors therefore need serialising.
  Full-precision fold equivalence is checked on blocks 0, 13 and 27.
  **Reproduced from AWQ:** activation-aware per-channel scaling, grid search over α, folding into preceding ops.
  **Not reproduced:** AWQ weight-clipping search (omitted to keep the quantizer identical across Q1/Q2/Q3) and the
  AWQ/TinyChat W4A16 kernels. Our models run dequantized FP16.
* **Q3:** unit = projection; sensitivity = isolated AWQ-quantizer layer-output error at b ∈ {2,3,4,8}; greedy knapsack
  (largest error reduction per extra packed byte) under the Q2-INT4 / Q2-INT3 packed-byte budgets. Three cost variants
  (relative error, absolute error, relative × parameter share) are compared on the dev set.
* Resources: nonzeros, nominal and metadata-inclusive bits, dense-FP16 vs bitmask-sparse vs packed bytes, compression
  time, prefill (512/2048) and 64-token decode latency (5 warmed reps), peak allocated memory. An optional 2:4
  semi-structured GEMM microbenchmark (Ampere+) is reported separately. The evaluated models always run dense.

### Task 2
* A: dense attention computes scores in the input dtype with an FP32 softmax. The tiled version uses an FP32 online
  softmax (exact) in two variants: autograd (stores tile intermediates, reported) and a hand-written tiled
  recomputation backward that saves only O and the log-sum-exp. Both are Python loops, not fused kernels.
  SDPA backends (flash / efficient / math / cudnn) are forced individually, and the default dispatch is recorded via
  `torch._fused_sdp_choice`.
* B: models are identical except for the operator (462,592 parameters each); training uses the supplied generator
  stream `make_example('train', K, regime, i)`, with a seed-specific permutation and seed-specific initialisation.
  Accuracy is the argmax over the value IDs 128-191 (chance 1/64); full-vocabulary accuracy is also saved.
  Window and dilated masks are explicit dense boolean masks passed to SDPA (a correctness implementation, not an
  efficient sparse kernel). Linear attention is evaluated exactly by chunked recurrence.
  **B3 intervention:** hybrid heads (2 × softmax window W=33, 2 × ELU+1 linear) with per-layer persistent state of
  exactly 16,896 B, matching the linear comparator. The prediction and the state-matching argument are written to
  `results/task2/partB/config.json` before training.
* C: the budget is the actual serialized size of the INT4 channel-K/token-V pre-question cache (group 64, FP16
  scale + FP16 offset, trailing L mod 64 tokens in FP16). Eviction keeps the largest FP16 position set that fits,
  including 2-byte position indices. Retention is shared across layers and heads. Question-aware scores use captured
  query projections and FP32 masked attention against the rotary-positioned cached keys, under the ordinary SDPA model
  (validated against eager attention weights in `tests/test_task2_kv.py`). The hybrid keeps 8 sink + 64 recent +
  top-scored positions in FP16 and stores the rest as complete INT2 64-position groups. Cache editing keeps absolute
  rotary positions (explicit `position_ids`) with physical `cache_position`s. Exact equivalence to masked full
  attention is tested on CPU and checked again on the real model in stage `validate`.

### Task 3
* The sampler is written once against an abstract LM state (`prefill/extend/crop`) and used for the toy Markov
  chi-square test, the real models and the speculative prefix bank. It covers stochastic acceptance
  `min(1, p/q)`, the normalised positive residual, the full-acceptance bonus token, rollback of both caches,
  variable proposal length (EOS / final-token truncation) and one-token rounds.
* Distillation: an exact 256-token update boundary. A response that straddles a boundary is split, and the student
  forward is recomputed after the optimizer step; teacher log-probs are reused. The per-update KL is normalised
  by the update's supervised tokens. Off- and on-policy runs share the prompt schedule rule and the LoRA
  initialisation per seed.
* Primary timing uses merged FP16 drafts. Adjacent target-only runs share the same seed, with counterbalanced order
  and draft order reversed between repetitions. Per-round timers separate draft, verify, accept/residual and rollback;
  prefill and host overhead are reported separately.

## Attribution of external ideas and code
No external implementation was copied. Algorithms re-implemented from the papers / public descriptions:
Wanda (Sun et al., 2024; per-output pruning metric and sequential calibration), OWL (Yin et al., 2024; outlier ratio
and lambda-mapping), AWQ (Lin et al., 2024; scale search `s = x̄^α`, normalisation and folding; clipping search omitted),
FlashAttention / FlashAttention-2 (online-softmax forward and the dS = P∘(dP − rowsum(dO∘O)) backward), Katharopoulos
et al. (ELU+1 linear attention), Longformer (local/dilated patterns), SnapKV (question-window scoring with max-pooling,
simplified and shared across heads/layers), KIVI (channel-wise K / token-wise V grouping), Leviathan et al. (exact
speculative sampling), DistillSpec / GKD (on-policy distillation). The HellaSwag preprocessing and `acc_norm`
convention follow EleutherAI lm-evaluation-harness (`hellaswag` task); the context/continuation split follows its
`HFLM._encode_pair`. The MQAR generator and data selections come from the course repository `atml-pa4-datasets`.
LLM coding assistance (Claude) was used to draft the code; all code was reviewed and tested by the author.
