"""Run every Task 1 stage end-to-end on CPU with tiny models and fake data (offline smoke test)."""
import sys, tempfile, importlib, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.smoke_harness import install
real = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "external" / "atml-pa4-datasets"
tmp = Path(tempfile.mkdtemp())
install(tmp, real)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
t1 = importlib.import_module("task1")
for st in ["baseline", "probe", "prune_uniform", "p3_select", "p3_final", "quant_uniform", "q3_select", "q3_final", "analysis"]:
    t0 = time.time(); t1.STAGES[st](); print("STAGE OK", st, f"{time.time()-t0:.1f}s", flush=True)
print("RESULTS IN", tmp / "results")
