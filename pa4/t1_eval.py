"""Task 1 quality evaluation: windowed perplexity and zero-shot HellaSwag (lm-evaluation-harness conventions).

Perplexity
    Each supplied window is an independent sequence (no state carried between windows/documents).
    ``score_target_offsets=[a, b]`` marks target positions ``token_ids[a:b]``; position 0 (the first token
    of every independently evaluated sequence) is never scored.  We save per-window summed NLL and
    scored-token counts so that whole windows can be bootstrap-resampled.

HellaSwag (lm-eval-harness task ``hellaswag``, YAML version 1.0)
    query   = preprocess(activity_label + ": " + ctx_a + " " + ctx_b.capitalize())
    choices = [preprocess(e) for e in endings];   continuation = " " + choice
    ll      = sum log p(continuation tokens | query)   (context/continuation split as HFLM._encode_pair)
    acc      = argmax ll ;  acc_norm = argmax ll / len(choice)   (character length, NOT token count)
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .common import data_root, read_jsonl

HELLASWAG_TASK_VERSION = "lm-eval-harness hellaswag v1.0 (query/choices preprocessing, target_delimiter=' ', acc_norm=len(choice) chars)"


# ----------------------------------------------------------------------------- data
def locked(name: str) -> List[dict]:
    return read_jsonl(data_root() / "data" / "public_locked" / name)


def load_windows(suite: str) -> List[dict]:
    fn = {"wikitext2": "wikitext2_test_windows_locked.jsonl.gz", "c4val": "c4_validation_windows_locked.jsonl.gz"}[suite]
    rows = locked(fn)
    assert sum(r["scored_tokens"] for r in rows) == 50000, f"{suite}: scored-token quota mismatch"
    for r in rows:
        a, b = r["score_target_offsets"]
        assert a == 1 and b - a == r["scored_tokens"] and len(r["token_ids"]) == b, "unexpected window format"
    return rows


def load_calibration(which: str = "calibration") -> torch.Tensor:
    fn = {"calibration": "c4_calibration_locked.jsonl.gz", "development": "c4_development_locked.jsonl.gz"}[which]
    rows = locked(fn)
    assert len(rows) == (128 if which == "calibration" else 32)
    assert all(len(r["token_ids"]) == 512 for r in rows)
    return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)


def calibration_ids(which="calibration") -> List[int]:
    fn = {"calibration": "c4_calibration_locked.jsonl.gz", "development": "c4_development_locked.jsonl.gz"}[which]
    return [r["source_row"] for r in locked(fn)]


def _hs_preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_hellaswag() -> List[dict]:
    rows = locked("hellaswag_val_locked.jsonl.gz")
    assert len(rows) == 2000 and [r["order"] for r in rows] == list(range(2000))
    out = []
    for r in rows:
        d = r["example"]
        ctx = d["ctx_a"] + " " + d["ctx_b"].capitalize()
        out.append({"order": r["order"], "source_row_index": r["source_row_index"], "ind": d.get("ind"),
                    "query": _hs_preprocess(d["activity_label"] + ": " + ctx),
                    "choices": [_hs_preprocess(e) for e in d["endings"]], "gold": int(d["label"])})
    return out


# ----------------------------------------------------------------------------- scoring helpers
@torch.no_grad()
def target_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, chunk: int = 0) -> torch.Tensor:
    """Return lp[b, t] = log p(input_ids[b, t+1] | input_ids[b, :t+1]) for t in [0, T-2] (float32).

    Hidden states are projected through the LM head in sequence chunks to bound memory (vocab 151,936).
    Right padding only; padded positions produce garbage that callers must mask.
    """
    out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state  # (B, T, H)
    B, T, _ = h.shape
    if chunk <= 0:  # bound the fp32 logit buffer to ~2 GB: B * chunk * V * ~10 bytes
        chunk = max(8, int(2e9 // (10 * B * model.config.vocab_size)))
    lp = torch.empty(B, T - 1, dtype=torch.float32, device=h.device)
    for s in range(0, T - 1, chunk):
        e = min(T - 1, s + chunk)
        logits = model.lm_head(h[:, s:e]).float()
        lp[:, s:e] = torch.log_softmax(logits, -1).gather(-1, input_ids[:, s + 1:e + 1, None]).squeeze(-1)
    return lp


@torch.no_grad()
def eval_ppl(model, windows: List[dict], batch_size: int = 8, device=None) -> Dict:
    """Per-window summed NLL over exactly the supplied scored targets."""
    device = device or model.device
    nll = np.zeros(len(windows))
    ntok = np.zeros(len(windows), dtype=np.int64)
    order = sorted(range(len(windows)), key=lambda i: -len(windows[i]["token_ids"]))  # length-sorted batches
    for bs in range(0, len(order), batch_size):
        idx = order[bs:bs + batch_size]
        L = max(len(windows[i]["token_ids"]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        am = torch.zeros(len(idx), L, dtype=torch.long)
        for j, i in enumerate(idx):
            t = windows[i]["token_ids"]
            ids[j, :len(t)] = torch.tensor(t)
            am[j, :len(t)] = 1
        ids, am = ids.to(device), am.to(device)
        lp = target_logprobs(model, ids, am)
        for j, i in enumerate(idx):
            a, b = windows[i]["score_target_offsets"]
            # target token positions a..b-1  <->  lp index a-1..b-2
            v = lp[j, a - 1:b - 1]
            assert torch.isfinite(v).all(), "non-finite log-probability"
            nll[i] = float(-v.double().sum())
            ntok[i] = b - a
    N = int(ntok.sum())
    mean_nll = float(nll.sum() / N)
    return {"N_scored_tokens": N, "mean_nll": mean_nll, "ppl": math.exp(mean_nll), "n_windows": len(windows),
            "per_window_nll": nll.tolist(), "per_window_ntok": ntok.tolist()}


@torch.no_grad()
def eval_calibration_nll(model, ids: torch.Tensor, batch_size: int = 8, device=None) -> Dict:
    """Mean next-token NLL on fixed 512-token sequences (first token excluded). Used as a calibration criterion."""
    device = device or model.device
    tot, n = 0.0, 0
    for s in range(0, ids.shape[0], batch_size):
        x = ids[s:s + batch_size].to(device)
        lp = target_logprobs(model, x, torch.ones_like(x))
        tot += float(-lp.double().sum())
        n += lp.numel()
    return {"mean_nll": tot / n, "ppl": math.exp(tot / n), "N_scored_tokens": n}


def _encode_pair(tok, context: str, continuation: str):
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


def build_hellaswag_requests(tok, examples: List[dict]) -> List[dict]:
    reqs = []
    for ex in examples:
        for c, choice in enumerate(ex["choices"]):
            ctx, cont = _encode_pair(tok, ex["query"], " " + choice)
            assert len(cont) > 0
            reqs.append({"order": ex["order"], "choice": c, "ctx": ctx, "cont": cont, "char_len": len(choice)})
    return reqs


@torch.no_grad()
def eval_hellaswag(model, requests: List[dict], examples: List[dict], batch_size: int = 32, device=None) -> Dict:
    """Score all 4 endings per example; returns per-example candidate log-likelihoods and accuracies."""
    device = device or model.device
    ll = {}
    order = sorted(range(len(requests)), key=lambda i: -(len(requests[i]["ctx"]) + len(requests[i]["cont"])))
    for bs in range(0, len(order), batch_size):
        idx = order[bs:bs + batch_size]
        seqs = [requests[i]["ctx"] + requests[i]["cont"] for i in idx]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        am = torch.zeros(len(idx), L, dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            am[j, :len(s)] = 1
        lp = target_logprobs(model, ids.to(device), am.to(device))
        for j, i in enumerate(idx):
            r = requests[i]
            a = len(r["ctx"])
            b = a + len(r["cont"])
            v = lp[j, a - 1:b - 1]
            assert torch.isfinite(v).all()
            ll[(r["order"], r["choice"])] = float(v.double().sum())
    per = []
    for ex in examples:
        lls = np.array([ll[(ex["order"], c)] for c in range(4)])
        lens = np.array([float(len(ch)) for ch in ex["choices"]])
        per.append({"order": ex["order"], "gold": ex["gold"], "ll": lls.tolist(),
                    "pred": int(lls.argmax()), "pred_norm": int((lls / lens).argmax()),
                    "correct": int(lls.argmax() == ex["gold"]), "correct_norm": int((lls / lens).argmax() == ex["gold"])})
    acc = float(np.mean([p["correct"] for p in per]))
    accn = float(np.mean([p["correct_norm"] for p in per]))
    return {"n": len(per), "acc": acc, "acc_norm": accn, "task_version": HELLASWAG_TASK_VERSION, "per_example": per}
