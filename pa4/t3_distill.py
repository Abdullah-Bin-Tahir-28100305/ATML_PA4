"""Task 3 distillation: prompt pool/schedule, batched sampling, off-/on-policy forward-KL LoRA distillation, merging.

Fixed protocol (assignment table): teacher Qwen2.5-1.5B-Instruct, student Qwen2.5-0.5B-Instruct + LoRA(r=8, alpha=16,
dropout 0, q/k/v/o); 40,000 teacher-scored response tokens per method per seed (30,000 math + 10,000 short-form);
caps 192 / 32; temperature 1, top-p 1; microbatch 1; one AdamW update (lr 3e-4, wd 0.01) per 256 teacher-scored tokens
(short final update); FP16 frozen backbone, FP32 adapters/optimiser, FP16 autocast + dynamic loss scaling, unscale before
clipping (global norm 1.0); KL normalised by the supervised tokens of each update.
"""
from __future__ import annotations

import math
import re
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .common import Timer, cuda_sync, data_root, read_jsonl, stable_int

QUOTA = {"math": 30000, "short": 10000}
CAP = {"math": 192, "short": 32}
UPDATE_TOKENS = 256
LR, WD, CLIP = 3e-4, 0.01, 1.0
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])


# ============================================================================ prompts
def train_pool() -> List[dict]:
    g = read_jsonl(data_root() / "data" / "public_locked" / "gsm8k_train_locked.jsonl.gz")
    s = read_jsonl(data_root() / "data" / "short_form" / "short_train.jsonl")
    pool = [{"id": f"GSM8K-train-{r['order']:04d}", "category": "math", "text": r["example"]["question"],
             "answer": r["example"]["answer"].split("####")[-1].strip()} for r in g]
    pool += [{"id": x["id"], "category": "short", "text": x["input"], "answer": x["answer"], "family": x["family"]} for x in s]
    assert len(pool) == 800
    return pool


def test_prompts() -> List[dict]:
    g = read_jsonl(data_root() / "data" / "public_locked" / "gsm8k_test_locked.jsonl.gz")
    s = read_jsonl(data_root() / "data" / "short_form" / "short_test.jsonl")
    out = [{"id": f"GSM8K-{r['order']:04d}", "domain": "math", "workload": "math", "text": r["example"]["question"],
            "answer": r["example"]["answer"].split("####")[-1].strip()} for r in g]
    out += [{"id": x["id"], "domain": "short", "workload": f"short_{x['split']}", "text": x["input"], "answer": x["answer"],
             "family": x["family"]} for x in s]
    assert len(out) == 120
    return out


def chat_ids(tok, text: str) -> List[int]:
    """Common non-thinking assistant format (Qwen2.5 chat template, default system prompt, generation prompt)."""
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)


def eos_ids(tok) -> List[int]:
    return sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")})


class Schedule:
    """Seeded round-robin permutation within each category; the next category is the one with the smaller fraction
    of its quota completed (ties -> math); prompts are reused after a category is exhausted."""

    def __init__(self, pool: List[dict], seed: int):
        self.by_cat = {c: [p for p in pool if p["category"] == c] for c in QUOTA}
        rng = np.random.default_rng(seed)
        self.perm = {c: rng.permutation(len(v)).tolist() for c, v in self.by_cat.items()}
        self.ptr = {c: 0 for c in QUOTA}
        self.done = {c: 0 for c in QUOTA}

    def finished(self):
        return all(self.done[c] >= QUOTA[c] for c in QUOTA)

    def next(self) -> Optional[dict]:
        open_c = [c for c in QUOTA if self.done[c] < QUOTA[c]]
        if not open_c:
            return None
        c = min(open_c, key=lambda c: (self.done[c] / QUOTA[c], 0 if c == "math" else 1))
        lst = self.by_cat[c]
        p = lst[self.perm[c][self.ptr[c] % len(lst)]]
        self.ptr[c] += 1
        return p

    def remaining(self, c):
        return QUOTA[c] - self.done[c]


# ============================================================================ sampling
@torch.no_grad()
def batched_sample(model, prompts: List[List[int]], caps: List[int], eos: Sequence[int], seed: int, greedy: bool = False,
                   temperature: float = 1.0, pad_id: int = 0) -> List[Dict]:
    """Left-padded batched sampling with a KV cache (full-vocabulary softmax, top-p = 1). Deterministic given seed+batch."""
    from transformers import DynamicCache

    dev = model.device
    B = len(prompts)
    L = max(len(p) for p in prompts)
    ids = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros(B, L, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p, device=dev)
        am[i, L - len(p):] = 1
    pos = (am.cumsum(-1) - 1).clamp_min(0)
    g = torch.Generator(device=dev).manual_seed(seed)
    cache = DynamicCache()
    out = model(input_ids=ids, attention_mask=am, position_ids=pos, past_key_values=cache, use_cache=True)
    logits = out.logits[:, -1].float()
    gen = [[] for _ in range(B)]
    alive = torch.ones(B, dtype=torch.bool, device=dev)
    reason = [None] * B
    caps_t = torch.tensor(caps, device=dev)
    cur_pos = pos[:, -1]
    eos_t = torch.tensor(list(eos), device=dev)
    for step in range(max(caps)):
        if greedy:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=g).squeeze(1)
        nxt = torch.where(alive, nxt, torch.full_like(nxt, pad_id))
        for i in torch.nonzero(alive).squeeze(1).tolist():
            gen[i].append(int(nxt[i]))
        is_eos = torch.isin(nxt, eos_t) & alive
        for i in torch.nonzero(is_eos).squeeze(1).tolist():
            reason[i] = "eos"
        alive = alive & ~is_eos
        hit_cap = alive & (torch.tensor([len(x) for x in gen], device=dev) >= caps_t)
        for i in torch.nonzero(hit_cap).squeeze(1).tolist():
            reason[i] = "cap"
        alive = alive & ~hit_cap
        if not alive.any():
            break
        am = torch.cat([am, torch.ones(B, 1, dtype=am.dtype, device=dev)], 1)
        cur_pos = cur_pos + 1
        out = model(input_ids=nxt[:, None], attention_mask=am, position_ids=cur_pos[:, None], past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1].float()
    return [{"tokens": gen[i], "termination": reason[i] or "cap"} for i in range(B)]


# ============================================================================ answers
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_math(text: str) -> Optional[str]:
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    cand = m[-1] if m else None
    if cand is None:
        nums = NUM.findall(text)
        if not nums:
            return None
        cand = nums[-1]
    nums = NUM.findall(cand)
    if not nums:
        return None
    v = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def norm_short(s: str) -> str:
    return s.strip().strip(".").strip().lower()


def score_response(item: dict, text: str, truncated: bool) -> Dict:
    if item["domain"] == "math":
        pred = extract_math(text)
        gold = item["answer"].replace(",", "")
        return {"pred": pred, "correct": int(pred is not None and float(pred) == float(gold)), "extractable": pred is not None,
                "truncated": truncated}
    t = text.strip()
    single = ("\n" not in t) and len(t) <= max(2 * len(item["answer"]), 16)
    return {"pred": t, "correct": int(norm_short(t) == norm_short(item["answer"])), "format_compliant": int(single),
            "truncated": truncated}


# ============================================================================ distillation
def make_student(base_name, seed, device="cuda"):
    from peft import LoraConfig, get_peft_model

    from .hf import load_model

    base = load_model(base_name, dtype=torch.float16, device=device)
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)  # identical LoRA initialisation for off- and on-policy at a given seed
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", bias="none", **LORA), autocast_adapter_dtype=True)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def lora_param_counts(model) -> Dict:
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return {"trainable_adapter_params": tr, "total_params": tot,
            "adapter_dtypes": sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})}


def kd_sum(student, teacher_logp: torch.Tensor, seq: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Sum over supervised positions of KL(p_T || q_phi) over the full common vocabulary (fp32)."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=seq.is_cuda):
        logits = student(input_ids=seq[None]).logits[0, positions]
    s_logp = torch.log_softmax(logits.float(), -1)
    V = min(s_logp.shape[-1], teacher_logp.shape[-1])
    return (teacher_logp[:, :V].exp() * (teacher_logp[:, :V] - s_logp[:, :V])).sum()


def distill(method: str, seed: int, teacher, tok, student, pool: List[dict], teacher_pool: Optional[Dict[str, dict]],
            log_fn=print) -> Dict:
    """Run one distillation (method in {'off_policy','on_policy'}) to the 40,000-token quota. Returns logs/costs."""
    dev = teacher.device
    eos = eos_ids(tok)
    sched = Schedule(pool, seed)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    params = [p for p in student.parameters() if p.requires_grad]
    presentations, updates = [], []
    cost = {"teacher_scoring_s": 0.0, "student_rollout_s": 0.0, "student_update_s": 0.0}
    upd_tokens, upd_kl, upd_idx = 0, 0.0, 0
    cycle_ptr = {}
    t_start = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def do_update(final=False):
        nonlocal upd_tokens, upd_kl, upd_idx
        if upd_tokens == 0:
            return
        with Timer() as t:
            scaler.unscale_(opt)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(UPDATE_TOKENS / upd_tokens)  # loss was sum_KL/256 -> mean KL over this update's tokens
            gn = torch.nn.utils.clip_grad_norm_(params, CLIP)
            s0 = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale() < s0
            opt.zero_grad(set_to_none=True)
        cost["student_update_s"] += t.elapsed
        updates.append({"update": upd_idx + 1, "tokens": upd_tokens, "mean_kl": upd_kl / upd_tokens, "grad_norm": float(gn),
                        "skipped_overflow": bool(skipped), "loss_scale": s0, "lr": LR, "final_short": final and upd_tokens < UPDATE_TOKENS,
                        "scored_tokens_cum": sum(sched.done.values()), "wall_s": time.perf_counter() - t_start})
        upd_idx += 1
        upd_tokens, upd_kl = 0, 0.0

    pres_i = 0
    while not sched.finished():
        item = sched.next()
        c = item["category"]
        p_ids = chat_ids(tok, item["text"])
        rseed = stable_int("rollout", method, seed, pres_i)
        if method == "off_policy":
            tp = teacher_pool[item["id"]]
            resp, term = tp["tokens"], tp["termination"]
            rseed = tp["seed"]
        else:
            student.eval()
            with Timer() as t:
                r = batched_sample(student, [p_ids], [CAP[c]], eos, rseed, pad_id=tok.pad_token_id or 0)[0]
            student.train()
            cost["student_rollout_s"] += t.elapsed
            resp, term = r["tokens"], r["termination"]
        n_allowed = min(len(resp), sched.remaining(c))
        truncated_quota = n_allowed < len(resp)
        seq = torch.tensor(p_ids + resp, device=dev)
        pos_all = torch.arange(len(p_ids) - 1, len(p_ids) - 1 + n_allowed, device=dev)
        with Timer() as t:
            with torch.no_grad():
                tl = teacher(input_ids=seq[None]).logits[0, pos_all].float()
                t_logp = torch.log_softmax(tl, -1)
        cost["teacher_scoring_s"] += t.elapsed
        # split this response's positions at exact 256-token update boundaries (recompute after each step)
        a = 0
        while a < n_allowed:
            b = min(n_allowed, a + (UPDATE_TOKENS - upd_tokens))
            with Timer() as t:
                loss_sum = kd_sum(student, t_logp[a:b], seq, pos_all[a:b])
                scaler.scale(loss_sum / UPDATE_TOKENS).backward()
            cost["student_update_s"] += t.elapsed
            upd_tokens += b - a
            upd_kl += float(loss_sum.detach())
            a = b
            if upd_tokens == UPDATE_TOKENS:
                do_update()
        sched.done[c] += n_allowed
        presentations.append({"i": pres_i, "source_id": item["id"], "category": c, "rollout_seed": rseed, "response_ids": resp,
                              "termination": term, "n_teacher_scored": n_allowed, "truncated_by_quota": truncated_quota,
                              "response_len": len(resp)})
        pres_i += 1
        if pres_i % 200 == 0:
            log_fn(f"    {method} s{seed}: {pres_i} presentations, scored={sched.done}, updates={upd_idx}")
    do_update(final=True)
    return {"method": method, "seed": seed, "presentations": presentations, "updates": updates, "costs": cost,
            "total_wall_s": time.perf_counter() - t_start, "n_updates": len(updates),
            "n_skipped_updates": sum(u["skipped_overflow"] for u in updates), "scored_tokens": dict(sched.done),
            "peak_alloc_bytes": torch.cuda.max_memory_allocated() if dev.type == "cuda" else None,
            "mean_response_len": {c: float(np.mean([p["response_len"] for p in presentations if p["category"] == c])) for c in QUOTA}}


def merge_adapter(base_name: str, adapter_dir, out_dir, device="cuda") -> Dict:
    """Merge a LoRA adapter into a fresh FP16 backbone and save it."""
    from peft import PeftModel

    from .hf import load_model

    with Timer() as t:
        base = load_model(base_name, dtype=torch.float16, device=device)
        pm = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = pm.merge_and_unload()
        merged = merged.half().eval()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    return {"merge_s": t.elapsed, "out_dir": str(out_dir)}
