"""Shared utilities: paths, seeding, JSON/JSONL IO, environment records, CUDA timing, bootstrap.

Every experiment script writes machine-readable outputs under ``results_dir()`` so that every
number in the report can be traced to a saved file.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

SEED = 6304
REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- paths
def data_root() -> Path:
    """Location of the course data repository (atml-pa4-datasets)."""
    return Path(os.environ.get("PA4_DATA", REPO_ROOT / "external" / "atml-pa4-datasets")).resolve()


def results_dir(*parts: str) -> Path:
    p = Path(os.environ.get("PA4_RESULTS", REPO_ROOT / "results")).resolve().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ckpt_dir(*parts: str) -> Path:
    """Large artefacts (checkpoints) - kept out of git; defaults inside results."""
    p = Path(os.environ.get("PA4_CKPT", Path(os.environ.get("PA4_RESULTS", REPO_ROOT / "results")) / "checkpoints")).resolve().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- seeding
def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stable_int(*parts: Any, bits: int = 63) -> int:
    msg = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], "big") % (2**bits)


# ----------------------------------------------------------------------------- IO
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    try:
        import torch

        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, torch.dtype):
            return str(o)
    except ImportError:
        pass
    raise TypeError(f"not JSON serializable: {type(o)}")


def save_json(path: Path | str, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, default=_json_default, sort_keys=False)
    os.replace(tmp, path)
    return path


def load_json(path: Path | str) -> Any:
    with open(path, encoding="utf8") as f:
        return json.load(f)


def read_jsonl(path: Path | str) -> List[dict]:
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    tmp = path.with_name(path.name + ".tmp")
    with op(tmp, "wt", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def append_jsonl(path: Path | str, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(row, default=_json_default, ensure_ascii=False) + "\n")


def done(path: Path | str) -> bool:
    """Resumability helper: a stage is skipped if its final output exists."""
    return Path(path).exists() and os.environ.get("PA4_FORCE", "0") != "1"


# ----------------------------------------------------------------------------- environment
def environment_record() -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        import torch

        rec["torch"] = torch.__version__
        rec["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            rec["cuda"] = torch.version.cuda
            rec["cudnn"] = torch.backends.cudnn.version()
            rec["device_name"] = torch.cuda.get_device_name(0)
            rec["device_capability"] = list(torch.cuda.get_device_capability(0))
            rec["device_total_mem_GB"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    except ImportError:
        pass
    for mod in ["transformers", "huggingface_hub", "datasets", "peft", "numpy", "scipy"]:
        try:
            rec[mod] = __import__(mod).__version__
        except Exception:
            rec[mod] = None
    try:
        rec["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        rec["nvidia_smi"] = None
    return rec


def device_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def check_same_device(stage_dir: Path, allow_mismatch: bool = False) -> str:
    """Latency comparisons are only matched on one GPU type.

    The first timing stage of a task records the device in ``<stage_dir>/timing_device.json``;
    later timing stages warn (or fail unless PA4_ALLOW_DEVICE_MISMATCH=1) if the device differs.
    """
    name = device_name()
    f = Path(stage_dir) / "timing_device.json"
    if f.exists():
        prev = load_json(f)["device_name"]
        if prev != name:
            msg = (f"[DEVICE MISMATCH] timing stages in {stage_dir} were started on '{prev}' but this runtime is "
                   f"'{name}'. Latency numbers would not be matched.")
            if allow_mismatch or os.environ.get("PA4_ALLOW_DEVICE_MISMATCH", "0") == "1":
                print("WARNING:", msg)
            else:
                raise RuntimeError(msg + " Switch runtime type or set PA4_ALLOW_DEVICE_MISMATCH=1 to override.")
    else:
        save_json(f, {"device_name": name, "first_recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return name


# ----------------------------------------------------------------------------- timing
def cuda_sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    """Wall-clock timer that synchronises CUDA before reading the clock."""

    def __init__(self, sync: bool = True):
        self.sync = sync
        self.elapsed = 0.0

    def __enter__(self):
        if self.sync:
            cuda_sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync:
            cuda_sync()
        self.elapsed = time.perf_counter() - self.t0


def time_fn(fn: Callable[[], Any], reps: int = 10, warmup: int = 3) -> Dict[str, Any]:
    """Run ``fn`` warmup times untimed, then ``reps`` synchronised timed repetitions (seconds)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        with Timer() as t:
            fn()
        times.append(t.elapsed)
    arr = np.array(times)
    return {"unit": "s", "reps": reps, "warmup": warmup, "mean": float(arr.mean()), "std": float(arr.std(ddof=1) if reps > 1 else 0.0),
            "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max()), "all": times}


@contextlib.contextmanager
def peak_memory():
    """Yields a dict filled with peak allocated / reserved bytes for the enclosed block."""
    import torch

    out: Dict[str, float] = {}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out["base_allocated_bytes"] = base
    yield out
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        out["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        out["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        out["peak_allocated_increment_bytes"] = out["peak_allocated_bytes"] - out["base_allocated_bytes"]


def free_cuda():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ----------------------------------------------------------------------------- statistics
def bootstrap_paired(values_a: Sequence[float], values_b: Sequence[float], stat: Callable[[np.ndarray, np.ndarray], float],
                     n_boot: int = 10000, seed: int = SEED, alpha: float = 0.05) -> Dict[str, float]:
    """Generic paired bootstrap: resample indices of paired units; ``stat(a_sub, b_sub)`` -> difference."""
    a = np.asarray(values_a)
    b = np.asarray(values_b)
    assert len(a) == len(b)
    rng = np.random.default_rng(seed)
    n = len(a)
    point = stat(a, b)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = stat(a[idx], b[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_units": int(n), "n_boot": int(n_boot),
            "boot_se": float(boots.std(ddof=1)), "p_two_sided_sign": float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))}


def bootstrap_mean_diff(a, b, **kw):
    """Paired mean difference mean(a) - mean(b)."""
    return bootstrap_paired(a, b, lambda x, y: float(np.mean(x) - np.mean(y)), **kw)


def bootstrap_ppl_diff(nll_a, ntok_a, nll_b, ntok_b, n_boot=10000, seed=SEED):
    """Paired bootstrap over whole evaluation windows. Pooled NLL is recomputed before exponentiating.

    ``nll_*`` are per-window *summed* NLLs, ``ntok_*`` per-window scored-token counts (identical for a and b).
    Returns PPL_a - PPL_b and the NLL difference.
    """
    nll_a, nll_b = np.asarray(nll_a, float), np.asarray(nll_b, float)
    nt = np.asarray(ntok_a, float)
    assert np.array_equal(nt, np.asarray(ntok_b, float)), "paired windows must have identical scored tokens"
    rng = np.random.default_rng(seed)
    n = len(nt)

    def ppl(s, t):
        return math.exp(s.sum() / t.sum())

    point = ppl(nll_a, nt) - ppl(nll_b, nt)
    point_nll = (nll_a.sum() - nll_b.sum()) / nt.sum()
    bp = np.empty(n_boot)
    bn = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        bp[i] = ppl(nll_a[idx], nt[idx]) - ppl(nll_b[idx], nt[idx])
        bn[i] = (nll_a[idx].sum() - nll_b[idx].sum()) / nt[idx].sum()
    return {"ppl_diff": float(point), "ppl_ci": [float(x) for x in np.quantile(bp, [0.025, 0.975])],
            "mean_nll_diff": float(point_nll), "mean_nll_ci": [float(x) for x in np.quantile(bn, [0.025, 0.975])],
            "n_windows": int(n), "n_boot": int(n_boot)}


def fmt_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)
