"""Task 3 evaluation: prefix banks, common-prefix distribution metrics, speculative benchmarks, cost model."""
from __future__ import annotations

import random
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .common import Timer, cuda_sync, peak_memory, stable_int, time_fn
from .t3_distill import batched_sample, chat_ids, eos_ids
from .t3_spec import HFState, speculative_generate, target_only_generate

BANK_BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]  # (lo, hi, n positions) as in setup_data.py
POS_BINS = [(1, 16), (17, 32), (33, 64), (65, 192)]


# ============================================================================ prefix banks
def bank_positions(pid: str, which: str, seq_len: int) -> List[int]:
    """Identical position-selection rule to the course script (random.Random seeded by prompt id and bank name)."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{which}")
    out = []
    for lo, hi, n in BANK_BINS:
        cand = list(range(lo, min(hi, seq_len) + 1))
        out.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return out


def bank_records(pid, domain, prompt_text, which, seq, seed, producer, extra=None):
    recs = []
    for pos in bank_positions(pid, which, len(seq)):
        r = {"prompt_id": pid, "domain": domain, "bank": which, "position": pos, "prompt": prompt_text,
             "response_prefix_token_ids": seq[:pos - 1], "source_length": len(seq), "source_generation_seed": seed,
             "producing_checkpoint": producer}
        if extra:
            r.update(extra)
        recs.append(r)
    return recs


def generate_bank_standalone(model, tok, prompts: List[dict], which: str, producer: str, base_seed: int, batch: int = 40) -> List[dict]:
    """Batched temperature-1 sampling, 192-token cap, EOS-aware; seed = base_seed + batch index (recorded)."""
    eos = eos_ids(tok)
    recs, seqs = [], {}
    for b0 in range(0, len(prompts), batch):
        chunk = prompts[b0:b0 + batch]
        seed = base_seed + b0
        res = batched_sample(model, [chat_ids(tok, p["text"]) for p in chunk], [192] * len(chunk), eos, seed, pad_id=tok.pad_token_id or 0)
        for p, r in zip(chunk, res):
            seqs[p["id"]] = r
            recs += bank_records(p["id"], p["domain"], p["text"], which, r["tokens"], seed, producer,
                                 {"termination": r["termination"], "batched_row": True})
    return recs, seqs


def generate_bank_speculative(target, draft, tok, prompts: List[dict], gamma: int = 4, base_seed: int = 6304 + 456) -> List[dict]:
    eos = eos_ids(tok)
    recs, seqs = [], {}
    for j, p in enumerate(prompts):
        seed = base_seed + 10007 * j
        g = torch.Generator(device=target.device).manual_seed(seed)
        st = speculative_generate(HFState(target), HFState(draft), chat_ids(tok, p["text"]), gamma, 192, eos, g)
        seqs[p["id"]] = {"tokens": st.tokens, "termination": st.stop}
        recs += bank_records(p["id"], p["domain"], p["text"], "exact_spec_original_gamma4", st.tokens, seed,
                             "exact speculative sampler: target Qwen2.5-1.5B-Instruct, draft original Qwen2.5-0.5B-Instruct, gamma=4",
                             {"termination": st.stop})
    return recs, seqs


# ============================================================================ distribution metrics on common prefixes
@torch.no_grad()
def dists_at(model, prompt_ids: List[int], longest: List[int], positions: List[int], vocab: int) -> torch.Tensor:
    """Next-token probabilities (fp32) after response prefixes of length pos-1 (all prefixes of one sequence)."""
    seq = torch.tensor([prompt_ids + longest], device=model.device)
    logits = model(input_ids=seq).logits[0]
    idx = torch.tensor([len(prompt_ids) + pos - 2 for pos in positions], device=model.device)
    return torch.softmax(logits[idx, :vocab].float(), -1)


def pair_metrics(p: torch.Tensor, q: torch.Tensor) -> Dict[str, np.ndarray]:
    lp, lq = torch.log(p.clamp_min(1e-30)), torch.log(q.clamp_min(1e-30))
    fkl = (p * (lp - lq)).sum(-1)
    rkl = (q * (lq - lp)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    agree = (p.argmax(-1) == q.argmax(-1)).float()
    return {"fwd_kl": fkl.cpu().numpy(), "rev_kl": rkl.cpu().numpy(), "tv": tv.cpu().numpy(),
            "greedy_agree": agree.cpu().numpy(), "exp_accept": (1 - tv).cpu().numpy()}


def group_bank(records: List[dict]) -> Dict[tuple, List[dict]]:
    g = {}
    for r in records:
        g.setdefault((r["bank"], r["prompt_id"]), []).append(r)
    return g


def evaluate_bank_metrics(target, drafts: Dict[str, object], tok, records: List[dict], vocab: int) -> List[dict]:
    """For every (bank, prompt): one target forward + one forward per draft over the longest saved prefix."""
    out = []
    for (bank, pid), rs in group_bank(records).items():
        rs = sorted(rs, key=lambda r: r["position"])
        longest = max(rs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
        for r in rs:  # all prefixes come from the same source sequence
            assert longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"]
        pids = chat_ids(tok, rs[0]["prompt"])
        poss = [r["position"] for r in rs]
        P = dists_at(target, pids, longest, poss, vocab)
        for dname, dm in drafts.items():
            Q = dists_at(dm, pids, longest, poss, vocab)
            m = pair_metrics(P, Q)
            for i, r in enumerate(rs):
                out.append({"bank": bank, "prompt_id": pid, "domain": r["domain"], "position": r["position"], "draft": dname,
                            **{k: float(v[i]) for k, v in m.items()}})
        del P
    return out


# ============================================================================ speculative benchmark
def run_pair(target, draft, prompt_ids, gamma, max_new, eos, seed, order: str, ignore_eos=False) -> Dict:
    """Adjacent speculative + target-only runs with the same seed; order in {'spec_first','target_first'}."""
    res = {}

    def spec():
        g = torch.Generator(device=target.device).manual_seed(seed)
        with peak_memory() as pm:
            st = speculative_generate(HFState(target), HFState(draft), prompt_ids, gamma, max_new, eos, g, ignore_eos=ignore_eos, timed=True)
        res["spec"] = {**st.summary(), "tokens": st.tokens, "peak": pm}

    def tgt():
        g = torch.Generator(device=target.device).manual_seed(seed)
        with peak_memory() as pm:
            st = target_only_generate(HFState(target), prompt_ids, max_new, eos, g, ignore_eos=ignore_eos, timed=True)
        res["target_only"] = {**st.summary(), "tokens": st.tokens, "peak": pm}

    for f in ((spec, tgt) if order == "spec_first" else (tgt, spec)):
        f()
    for k in ("spec", "target_only"):
        t = res[k]["times_s"]
        n = res[k]["n_out"]
        res[k]["tok_per_s_total"] = n / t["total"] if t["total"] > 0 else None
        res[k]["tok_per_s_decode"] = n / (t["total"] - t["prefill"]) if t["total"] > t["prefill"] else None
        res[k]["host_overhead_s"] = t["total"] - sum(t[x] for x in ("prefill", "draft", "verify", "accept", "rollback"))
    res["throughput_ratio_total"] = (res["spec"]["tok_per_s_total"] / res["target_only"]["tok_per_s_total"]
                                     if res["spec"]["tok_per_s_total"] and res["target_only"]["tok_per_s_total"] else None)
    res["latency_ratio"] = res["spec"]["times_s"]["total"] / res["target_only"]["times_s"]["total"]
    return res


@torch.no_grad()
def isolated_costs(model, tok, prompt_lengths=(64, 128, 256, 512), gammas=(2, 4), reps=10) -> Dict:
    """Single-token decode step and (gamma+1)-token verification latency at several cached prompt lengths."""
    out = {}
    V = model.config.vocab_size
    g = torch.Generator(device="cpu").manual_seed(6304)
    for L in prompt_lengths:
        ids = torch.randint(0, min(V, 150000), (L + 8,), generator=g).tolist()
        st = HFState(model)
        st.prefill(ids[:L])

        def step(n):
            st.extend(ids[L:L + n])
            st.crop(L)

        r = {"step1": time_fn(lambda: step(1), reps=reps, warmup=3)}
        for gm in gammas:
            r[f"verify{gm + 1}"] = time_fn(lambda gm=gm: step(gm + 1), reps=reps, warmup=3)
        out[str(L)] = r
    return out


def projected_speedup(alpha: float, gamma: int, c: float, v: float) -> float:
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma: int, c: float, v: float) -> Optional[float]:
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - (gamma * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi
