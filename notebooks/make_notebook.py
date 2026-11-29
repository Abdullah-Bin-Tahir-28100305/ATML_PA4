"""Builds notebooks/PA4_colab.ipynb (run: python notebooks/make_notebook.py)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})


md(r"""
# PA4 — Efficient LLM inference (Tasks 1–3) — Colab driver

**Before the first run:** upload `atml-pa4.zip` to `MyDrive/ATML_PA4/` in Google Drive.

**How this notebook is organised**
* Every heavy cell runs one *resumable stage*. Results go to `MyDrive/ATML_PA4/results/`. If Colab disconnects, re-run
  **cell 1 (session setup)** and then re-run the interrupted cell; finished work is skipped automatically.
* **Cell 1 must be run at the start of every session** (after every runtime change or disconnect).
* Each cell header gives: ⏱ estimated time on the recommended runtime · 🖥 recommended runtime · whether CPU is enough.
* **Timing consistency:** latency comparisons are only matched on one GPU type. The code records the GPU used by the
  first timing stage of each task, and refuses to run later timing stages of that task on a different GPU type.
  So run all *timed* cells of one task on the same runtime type.

| Block | Cells | Recommended runtime | Est. time |
|---|---|---|---|
| Setup (data preparation, tests) | 2–3 | **CPU** | 15–30 min |
| Task 1 compression | 4–11 | **L4** (A100 ≈1.5× faster) | ~3 h on L4 |
| Task 2A attention benchmark | 13 | **A100** preferred (shows FlashAttention backend); L4 OK | ~20 min |
| Task 2B MQAR | 14–16 | data: CPU; training+sweep: **T4** | ~1 h on T4 |
| Task 2C KV cache | 18–20 | **L4** | ~45 min |
| Task 3 distillation + speculative decoding | 22–31 | **L4** (A100 gives little gain: batch-1 decoding is launch-bound) | ~6–7 h on L4 |
| Analyses | 12, 17, 21, 32 | **CPU** | minutes |

Approximate Colab Pro costs: T4 ≈ 1.8 CU/h, L4 ≈ 4.8 CU/h, A100 ≈ 12 CU/h (these change; check Colab's indicator).
""")

md(r"""## 1 · Session setup — run at the start of EVERY session (⏱ 1–2 min · any runtime)""")
code(r"""
import os, subprocess, sys, zipfile, shutil, pathlib
from google.colab import drive
drive.mount('/content/drive')
BASE = pathlib.Path('/content/drive/MyDrive/ATML_PA4')
ZIP = BASE / 'atml-pa4.zip'
CODE = pathlib.Path('/content/atml-pa4')
assert ZIP.exists(), f'Upload atml-pa4.zip to {BASE}'
if CODE.exists():
    shutil.rmtree(CODE)
with zipfile.ZipFile(ZIP) as z:
    z.extractall('/content')
os.environ['PA4_DATA'] = str(BASE / 'atml-pa4-datasets')      # course data repo (+ prepared files) lives on Drive
os.environ['PA4_RESULTS'] = str(BASE / 'results')               # all results/checkpoints persist on Drive
PA4_DATA, PA4_RESULTS = os.environ['PA4_DATA'], os.environ['PA4_RESULTS']   # python names used by $-expansion in ! cells
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.chdir(CODE)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout or 'CPU runtime')
import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)
""")

md(r"""## 2 · Course data preparation — ONCE (⏱ 10–30 min · **CPU runtime is enough**)
Clones `atml-pa4-datasets` into Drive and runs `setup_data.py --public`. On first run this also writes
`data/local_source_revisions.json`, which pins dataset and model commits. **Keep this file** (report it).
C4 streaming can be slow. Re-running is safe because finished files are skipped.""")
code(r"""
DATA = pathlib.Path(os.environ['PA4_DATA'])
if not (DATA / 'scripts').exists():
    subprocess.run(['git', 'clone', 'https://github.com/AbDu11aHHH/atml-pa4-datasets', str(DATA)], check=True)
!cd "$PA4_DATA" && python scripts/setup_data.py --public && python scripts/check_setup.py && python scripts/validate_assets.py | tail -3
""")

md(r"""## 3 · Unit tests (optional, ⏱ ~2 min · **CPU**)
These run on tiny random models: packing, AWQ fold equivalence, exact sparsity budgets, KV cache-editing equivalence,
importance vs. eager attention, and sampler rollback/χ² (20k samples).""")
code(r"""
!python -m unittest discover -s tests -p "test_*.py" 2>&1 | tail -5
""")

md(r"""---
# Task 1 — pruning and quantization of Qwen2.5-1.5B (run cells 4–11 on the SAME GPU type, recommended **L4**)""")
md(r"""### 4 · Baseline FP16 (⏱ ~10 min L4 · GPU)
Enumeration and tied-weight tests, both PPL suites (50,000 tokens each), all 2,000 HellaSwag examples, storage, latency.
Also the 2:4 GEMM microbenchmark (A100/L4 only).""")
code(r"""!python scripts/task1.py --stage baseline""")
md(r"""### 5 · Sensitivity probe on calibration data (⏱ ~10 min L4 · GPU; touches no test data)""")
code(r"""!python scripts/task1.py --stage probe""")
md(r"""### 6 · P1 magnitude + P2 Wanda (25/50/75%) + 2:4 diagnostic (⏱ ~35 min L4 · GPU)""")
code(r"""!python scripts/task1.py --stage prune_uniform""")
md(r"""### 7 · P3 selection on the 32-sequence dev set (⏱ ~25 min L4 · GPU; 18 candidates, no test data)""")
code(r"""!python scripts/task1.py --stage p3_select""")
md(r"""### 8 · P3 final (selected allocations at 50% / 75%) (⏱ ~10 min L4 · GPU)""")
code(r"""!python scripts/task1.py --stage p3_final""")
md(r"""### 9 · Q1 RTN + Q2 AWQ-style at 8/4/3 bits (⏱ ~40 min L4 · GPU)""")
code(r"""!python scripts/task1.py --stage quant_uniform""")
md(r"""### 10 · Q3 selection on the dev set (⏱ ~25 min L4 · GPU; no test data)""")
code(r"""!python scripts/task1.py --stage q3_select""")
md(r"""### 11 · Q3 final (INT4- and INT3-budget allocations) (⏱ ~10 min L4 · GPU)""")
code(r"""!python scripts/task1.py --stage q3_final""")
md(r"""### 12 · Task 1 analysis (⏱ ~2 min · **CPU**)""")
code(r"""!python scripts/task1.py --stage analysis && head -5 "$PA4_RESULTS/task1/summary_table.csv" """)

md(r"""---
# Task 2""")
md(r"""### 13 · Part A — exact attention operators (⏱ ~20 min A100 / ~30 min L4 · GPU)
Correctness (vs. FP32/FP64 references), causality, edge cases, then latency and memory for every method, dtype and length.
Unsupported backends and OOM are recorded rather than treated as errors.""")
code(r"""!python scripts/task2a.py --stage all""")
md(r"""### 14 · Part B — generator checks + training streams (⏱ ~5 min · **CPU**)""")
code(r"""!python scripts/task2b.py --stage data""")
md(r"""### 15 · Part B — train all MQAR models, 14 configs × 3 seeds (⏱ ~45–70 min **T4** · GPU)
Resumable per run. Learning curves, final checkpoints, per-query test predictions and the test-time W=64 mask control.""")
code(r"""!python scripts/task2b.py --stage train""")
md(r"""### 16 · Part B — forward-only inference sweep T ∈ {256,1024,4096,8192} (⏱ ~5 min · **same GPU type as cell 15**)""")
code(r"""!python scripts/task2b.py --stage sweep""")
md(r"""### 17 · Part B analysis (⏱ ~2 min · **CPU**)""")
code(r"""!python scripts/task2b.py --stage analysis""")
md(r"""### 18 · Part C — C1 cache validation on 6 fixed prompts (⏱ ~5 min **L4** · GPU)""")
code(r"""!python scripts/task2c.py --stage validate""")
md(r"""### 19 · Part C — all 180 prompts × (FP16 reference + 5 compressed caches) (⏱ ~35 min L4 · GPU; resumable per prompt)""")
code(r"""!python scripts/task2c.py --stage evaluate""")
md(r"""### 20 · Part C — C5 packed encode/decode + decode-step benchmark (⏱ ~5 min · **same GPU type as cell 19**)""")
code(r"""!python scripts/task2c.py --stage systems""")
md(r"""### 21 · Part C analysis (⏱ ~2 min · **CPU**)""")
code(r"""!python scripts/task2c.py --stage analysis""")

md(r"""---
# Task 3 — run cells 22–31 on the SAME GPU type (recommended **L4**), except cell 23 (CPU)""")
md(r"""### 22 · Tokenizer/template agreement, split-prefill and cache-crop consistency, padding check (⏱ ~5 min · GPU)""")
code(r"""!python scripts/task3.py --stage checks""")
md(r"""### 23 · Exact-sampler χ² tests, 100,000 sequences per variant (⏱ ~6 min · **CPU**)""")
code(r"""!python scripts/task3.py --stage sampler_tests""")
md(r"""### 24 · Prefix banks: teacher, original draft, exact speculative γ=4 (⏱ ~15 min L4 · GPU)""")
code(r"""!python scripts/task3.py --stage banks""")
md(r"""### 25 · Frozen teacher-response pool for off-policy training (⏱ ~5 min L4 · GPU)""")
code(r"""!python scripts/task3.py --stage teacher_pool""")
md(r"""### 26 · Distillation: off-/on-policy × seeds 6304/6305 + merge (⏱ ~1.5–2.5 h L4 · GPU; resumable per run)""")
code(r"""!python scripts/task3.py --stage distill""")
md(r"""### 27 · Own-policy prefix banks of the 4 trained students (⏱ ~5 min · GPU)""")
code(r"""!python scripts/task3.py --stage student_banks""")
md(r"""### 28 · Common-prefix KL / TV / agreement / 1−TV for 5 drafts on 7 banks (⏱ ~15 min · GPU)""")
code(r"""!python scripts/task3.py --stage bank_metrics""")
md(r"""### 29 · Isolated draft/target decode costs + unmerged-adapter wrapper (⏱ ~5 min · GPU, same type as cell 30)""")
code(r"""!python scripts/task3.py --stage costs""")
md(r"""### 30 · Speculative benchmark: 120 prompts × γ∈{2,4} × 2 reps × 5 drafts + adjacent target-only, plus the fixed-64 diagnostic (⏱ ~2.5–3.5 h L4 · GPU; resumable)""")
code(r"""!python scripts/task3.py --stage spec_bench""")
md(r"""### 31 · Standalone draft accuracy (512/32 caps, 2 reps) (⏱ ~10 min · GPU)""")
code(r"""!python scripts/task3.py --stage standalone""")
md(r"""### 32 · Task 3 analysis (⏱ ~3 min · **CPU**)""")
code(r"""!python scripts/task3.py --stage analysis""")

md(r"""---
## 33 · Package results for GitHub (⏱ ~2 min · **CPU**)
Builds `MyDrive/ATML_PA4/github_repo/`: code plus machine-readable results and figures. Checkpoints (`*.pt`,
merged models, adapters) and the regenerable MQAR training-stream caches are excluded. Commit this folder to your
public GitHub repository.""")
code(r"""
import shutil, fnmatch
DST = BASE / 'github_repo'
if DST.exists(): shutil.rmtree(DST)
shutil.copytree(CODE, DST, ignore=shutil.ignore_patterns('__pycache__', 'results', 'external'))
def ign(d, names):
    return [n for n in names if n in ('checkpoints', 'train_cache') or fnmatch.fnmatch(n, '*.pt') or fnmatch.fnmatch(n, '*.safetensors')]
shutil.copytree(BASE / 'results', DST / 'results', ignore=ign)
shutil.copy(pathlib.Path(os.environ['PA4_DATA']) / 'data' / 'local_source_revisions.json', DST / 'results' / 'local_source_revisions.json')
subprocess.run(f'{sys.executable} -m pip freeze > "{DST}/results/pip_freeze.txt"', shell=True)
print(subprocess.run(['du', '-sh', str(DST)], capture_output=True, text=True).stdout)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
Path(__file__).with_name("PA4_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", len(cells), "cells")
