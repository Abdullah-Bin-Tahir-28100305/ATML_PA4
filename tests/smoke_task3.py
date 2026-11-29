"""Offline smoke test of every Task 3 stage (tiny models, fake tokenizer, reduced quotas)."""
import sys, tempfile, importlib, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import smoke_harness as SH
real = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp()); SH.install(tmp, real)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
t = importlib.import_module("task3")
for st in ["checks", "sampler_tests", "banks", "teacher_pool", "distill", "student_banks", "bank_metrics", "costs", "spec_bench", "standalone", "analysis"]:
    t0 = time.time(); t.STAGES[st](); print("STAGE OK", st, f"{time.time()-t0:.1f}s", flush=True)
print(tmp)
