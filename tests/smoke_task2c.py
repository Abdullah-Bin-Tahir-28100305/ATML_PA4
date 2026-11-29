"""Offline smoke test of Task 2C (tiny model, fake 4-char tokenizer)."""
import sys, tempfile, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import smoke_harness as SH
SH.FakeTokenizer.CHUNK = 4
real = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp()); SH.install(tmp, real)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
t = importlib.import_module("task2c")
for st in ["validate", "evaluate", "systems", "analysis"]:
    getattr(t, f"stage_{st}")(); print("STAGE OK", st, flush=True)
print(tmp)
