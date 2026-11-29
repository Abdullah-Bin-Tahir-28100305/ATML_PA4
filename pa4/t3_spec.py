"""Task 3: exact speculative sampling (Leviathan et al., 2023) for batch size 1, written once against an abstract
LM-state interface so that the *same* sampler code is used for the toy Markov chi-square test and for Qwen models.

LM state interface
    prefill(tokens)        put tokens into the cache (no distribution returned)
    extend(tokens) -> P    append tokens; returns next-token probabilities (fp32, [len(tokens), V]) after each token
    crop(n)                keep only the first n cached tokens
    length                 number of cached tokens

Invariant between rounds: every emitted token except the last one is in both caches ("pending" tokens are fed at the
start of the next round).  After verification the target cache is cropped to (context + accepted proposals) and the
draft cache to the longest prefix it holds that is consistent with the emitted continuation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch


def _sync(dev):
    if isinstance(dev, torch.device) and dev.type == "cuda" or (isinstance(dev, str) and dev.startswith("cuda")):
        torch.cuda.synchronize()


class MarkovState:
    """Order-1 Markov LM over V symbols: next ~ T[last token]. Used for exact joint-distribution tests."""

    def __init__(self, trans: torch.Tensor):
        self.T = trans.float()
        self.toks: List[int] = []
        self.device = trans.device
        self.forward_calls = 0

    @property
    def length(self):
        return len(self.toks)

    def prefill(self, tokens):
        self.toks = list(tokens)

    def extend(self, tokens):
        self.forward_calls += 1
        self.toks += list(tokens)
        return self.T[torch.tensor(tokens, device=self.device)]

    def crop(self, n):
        self.toks = self.toks[:n]


class HFState:
    """Hugging Face causal LM + DynamicCache; temperature-adjusted full-vocabulary softmax (top-p = 1)."""

    def __init__(self, model, temperature: float = 1.0, vocab_limit: Optional[int] = None):
        self.model = model
        self.temperature = temperature
        self.device = model.device
        self.cache = None
        self.forward_calls = 0
        self.vocab_limit = vocab_limit

    @property
    def length(self):
        return 0 if self.cache is None else self.cache.get_seq_length()

    @torch.no_grad()
    def _fwd(self, tokens):
        from transformers import DynamicCache

        if self.cache is None:
            self.cache = DynamicCache()
        n0 = self.length
        ids = torch.tensor([list(tokens)], device=self.device)
        cpos = torch.arange(n0, n0 + len(tokens), device=self.device)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True, cache_position=cpos,
                         position_ids=cpos[None])
        self.forward_calls += 1
        return out.logits[0]

    def prefill(self, tokens):
        self.cache = None
        if len(tokens):
            self._fwd(tokens)

    def extend(self, tokens):
        logits = self._fwd(tokens).float()
        if self.vocab_limit:
            logits = logits[:, : self.vocab_limit]
        return torch.softmax(logits / self.temperature, -1)

    def crop(self, n):
        self.cache.crop(n)


@dataclass
class GenStats:
    tokens: List[int] = field(default_factory=list)
    rounds: int = 0
    proposed: int = 0
    examined: int = 0
    accepted: int = 0
    target_passes: int = 0
    draft_passes: int = 0
    bonus_tokens: int = 0
    residual_tokens: int = 0
    fully_accepted_rounds: int = 0
    one_token_rounds: int = 0
    accepted_per_round: List[int] = field(default_factory=list)
    stop: str = ""
    t: Dict[str, float] = field(default_factory=lambda: {"prefill": 0.0, "draft": 0.0, "verify": 0.0, "accept": 0.0, "rollback": 0.0, "total": 0.0})

    def summary(self) -> Dict:
        n = max(len(self.tokens), 1)
        return {"n_out": len(self.tokens), "rounds": self.rounds, "proposed": self.proposed, "examined": self.examined,
                "accepted": self.accepted, "acc_per_examined": self.accepted / self.examined if self.examined else None,
                "acc_per_proposed": self.accepted / self.proposed if self.proposed else None,
                "mean_accepted_prefix_per_verification": self.accepted / self.target_passes if self.target_passes else None,
                "target_passes": self.target_passes, "target_passes_per_token": self.target_passes / n,
                "draft_passes": self.draft_passes, "bonus_tokens": self.bonus_tokens, "residual_tokens": self.residual_tokens,
                "fully_accepted_rounds": self.fully_accepted_rounds, "one_token_rounds": self.one_token_rounds,
                "stop": self.stop, "times_s": dict(self.t)}


def _sample(p: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(p, 1, generator=gen))


def speculative_generate(target, draft, prompt: Sequence[int], gamma: int, max_new: int, eos_ids: Sequence[int],
                         gen: torch.Generator, residual_mode: str = "correct", ignore_eos: bool = False,
                         timed: bool = False) -> GenStats:
    """Exact speculative sampling. residual_mode='p' is a deliberately INCORRECT negative control
    (samples from p instead of the normalised positive residual after a rejection)."""
    st = GenStats()
    dev = target.device
    eos = set() if ignore_eos else set(eos_ids)
    clock = time.perf_counter

    def tick():
        if timed:
            _sync(dev)
        return clock()

    t_all = tick()
    target.prefill(prompt[:-1])
    draft.prefill(prompt[:-1])
    t1 = tick(); st.t["prefill"] += t1 - t_all
    t_pend = [prompt[-1]]  # emitted/prompt tokens not yet in the target cache
    d_pend = [prompt[-1]]  # ... not yet in the draft cache
    out: List[int] = []
    while len(out) < max_new:
        g = min(gamma, max_new - len(out) - 1)  # final-token truncation: never propose past the cap
        st.rounds += 1
        # ---- draft proposals
        t0 = tick()
        props, qs, fed = [], [], []
        d_len0 = draft.length
        if g > 0:
            q = draft.extend(d_pend)[-1]
            st.draft_passes += 1
            fed_pend = list(d_pend)
            d_pend = []
            for i in range(g):
                x = _sample(q, gen)
                props.append(x)
                qs.append(q)
                if x in eos or i == g - 1:
                    break
                q = draft.extend([x])[-1]
                st.draft_passes += 1
                fed.append(x)
        else:
            fed_pend = []
            st.one_token_rounds += 1
        t1 = tick(); st.t["draft"] += t1 - t0
        # ---- single target verification pass over pending + proposals
        t_len0 = target.length
        P = target.extend(t_pend + props)
        st.target_passes += 1
        base = len(t_pend) - 1
        t2 = tick(); st.t["verify"] += t2 - t1
        # ---- accept / reject
        new: List[int] = []
        n_acc = 0
        rejected = False
        for i, x in enumerate(props):
            p, q = P[base + i], qs[i]
            st.examined += 1
            u = float(torch.rand((), generator=gen, device=gen.device))
            if u < min(1.0, float(p[x]) / max(float(q[x]), 1e-30)):
                new.append(x)
                n_acc += 1
                if x in eos:
                    break
            else:
                if residual_mode == "correct":
                    r = torch.clamp(p - q, min=0)
                    s = float(r.sum())
                    y = _sample(r / s, gen) if s > 0 else _sample(p, gen)
                elif residual_mode == "p":
                    y = _sample(p, gen)
                else:
                    raise ValueError(residual_mode)
                new.append(y)
                st.residual_tokens += 1
                rejected = True
                break
        st.proposed += len(props)
        st.accepted += n_acc
        st.accepted_per_round.append(n_acc)
        if not rejected and not (new and new[-1] in eos):
            y = _sample(P[base + len(props)], gen)  # bonus token from the target after the accepted prefix
            new.append(y)
            st.bonus_tokens += 1 if props else 0
            if props:
                st.fully_accepted_rounds += 1
        t3 = tick(); st.t["accept"] += t3 - t2
        # ---- cache rollback / advancement
        # target was fed  t_pend + props : keep t_pend + accepted proposals; the residual/bonus token becomes pending
        target.crop(t_len0 + len(t_pend) + n_acc)
        t_pend = new[n_acc:]
        if g > 0:
            # draft was fed  fed_pend + props[:-1] (=fed): its longest prefix consistent with the emitted tokens is
            # fed_pend + props[:min(n_acc, len(fed))]; everything emitted after that must be fed next round
            k = min(n_acc, len(fed))
            draft.crop(d_len0 + len(fed_pend) + k)
            d_pend = new[k:]
        else:
            d_pend = d_pend + new
        t4 = tick(); st.t["rollback"] += t4 - t3
        # ---- emit with EOS / cap truncation
        room = max_new - len(out)
        new = new[:room]
        for j, x in enumerate(new):
            if x in eos:
                new = new[:j + 1]
                break
        out += new
        if out and out[-1] in eos:
            st.stop = "eos"
            break
    if not st.stop:
        st.stop = "cap"
    st.tokens = out
    st.t["total"] = tick() - t_all
    return st


def target_only_generate(target, prompt: Sequence[int], max_new: int, eos_ids: Sequence[int], gen: torch.Generator,
                         ignore_eos: bool = False, timed: bool = False) -> GenStats:
    """Ordinary autoregressive sampling with the same state interface and sampling primitive."""
    st = GenStats()
    dev = target.device
    eos = set() if ignore_eos else set(eos_ids)

    def tick():
        if timed:
            _sync(dev)
        return time.perf_counter()

    t_all = tick()
    target.prefill(prompt[:-1])
    st.t["prefill"] = tick() - t_all
    pend = [prompt[-1]]
    out = []
    while len(out) < max_new:
        t0 = tick()
        p = target.extend(pend)[-1]
        st.target_passes += 1
        t1 = tick(); st.t["verify"] += t1 - t0
        x = _sample(p, gen)
        out.append(x)
        pend = [x]
        st.t["accept"] += tick() - t1
        if x in eos:
            st.stop = "eos"
            break
    st.stop = st.stop or "cap"
    st.rounds = st.target_passes
    st.tokens = out
    st.t["total"] = tick() - t_all
    return st


# ----------------------------------------------------------------------------- toy exact-distribution test
def markov_joint(init_tok: int, T: torch.Tensor, length: int, eos: Optional[int] = None) -> Dict[tuple, float]:
    """Exact distribution of generated sequences (stopping at eos if given) of at most ``length`` tokens."""
    V = T.shape[0]
    T = T.double() / T.double().sum(-1, keepdim=True)
    out = {}

    def rec(prefix, last, prob):
        if len(prefix) == length or (eos is not None and prefix and prefix[-1] == eos):
            out[tuple(prefix)] = out.get(tuple(prefix), 0.0) + prob
            return
        for v in range(V):
            rec(prefix + [v], v, prob * float(T[last, v]))

    rec([], init_tok, 1.0)
    return out


def chi_square_test(samples: List[tuple], probs: Dict[tuple, float]) -> Dict:
    from collections import Counter

    from scipy import stats

    n = len(samples)
    cnt = Counter(samples)
    assert set(cnt) <= set(probs), "sampled a sequence with zero target probability"
    keys = sorted(probs)
    obs = [cnt.get(k, 0) for k in keys]
    tot = sum(probs[k] for k in keys)
    exp = [probs[k] / tot * n for k in keys]
    chi2, p = stats.chisquare(obs, exp)
    return {"n": n, "categories": len(keys), "df": len(keys) - 1, "chi2": float(chi2), "p_value": float(p),
            "min_expected": float(min(exp)), "rows": [{"seq": list(k), "target_prob": probs[k], "expected": e, "observed": o}
                                                      for k, o, e in zip(keys, obs, exp)]}
