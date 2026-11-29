"""Task 1 conditions (P1/P2/P3, Q1/Q2/Q3, 2:4), sensitivity probes and allocation rules."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .t1_compress import (PROJ_NAMES, INPUT_GROUP, awq_fp_equivalence_check, awq_quantize_layer, eligible_linears,
                          get_module, layerwise_pipeline, nm_mask_from_scores, packed_tensor_bytes, per_row_counts,
                          pruning_scores, rel_output_error, row_mask_from_scores, unit_key)

S_MIN, S_MAX = 0.10, 0.85
ALLOWED_BITS = (2, 3, 4, 8)


def unit_shapes(model) -> Dict[str, Tuple[int, int]]:
    return {unit_key(i, n): tuple(m.weight.shape) for i, n, m in eligible_linears(model)}


# ============================================================================ pruning conditions
@torch.no_grad()
def prune_model(model, calib_ids, method: str, zeros_per_unit: Optional[Dict[str, int]] = None,
                uniform_sparsity: Optional[float] = None, nm: bool = False, measure_error: bool = True,
                batch_size: int = 8) -> Dict:
    """Unstructured per-output-row pruning with magnitude or Wanda scores (or 2:4 with Wanda scores).

    Exactly one of ``zeros_per_unit`` (P3 allocations), ``uniform_sparsity`` (P1/P2) or ``nm`` must be given.
    Calibration activations propagate through the already-pruned blocks (Wanda reference convention).
    """
    assert sum(x is not None and x is not False for x in (zeros_per_unit, uniform_sparsity, nm or None)) == 1

    def fn(li, layer, stats, ctx):
        rep = {}
        for n in PROJ_NAMES:
            m = get_module(layer, n)
            W = m.weight.data
            dout, din = W.shape
            g = INPUT_GROUP[n]
            S = pruning_scores(W, method, stats.col_norm(g) if method == "wanda" else None)
            if nm:
                mask = nm_mask_from_scores(S, 2, 4)
            elif uniform_sparsity is not None:
                k = int(round(uniform_sparsity * din))
                mask = row_mask_from_scores(S, k)
            else:
                k = per_row_counts(zeros_per_unit[unit_key(li, n)], dout, din).to(W.device)
                mask = row_mask_from_scores(S, k)
            W_new = W.clone()
            W_new[mask] = 0
            r = {"zeros": int(mask.sum()), "numel": W.numel()}
            if measure_error:
                r.update(rel_output_error(W, W_new, stats.gram[g]))
            m.weight.data.copy_(W_new)
            rep[n] = r
            del S, mask, W_new
        return rep

    reports = layerwise_pipeline(model, calib_ids, fn, propagate="compressed", gram=measure_error, batch_size=batch_size)
    return flatten_reports(reports)


def flatten_reports(reports: List[Dict]) -> Dict[str, Dict]:
    out = {}
    for li, rep in enumerate(reports):
        for n, r in rep.items():
            if n in PROJ_NAMES:
                out[unit_key(li, n)] = r
    return out


# ============================================================================ quantization conditions
@torch.no_grad()
def quantize_model(model, calib_ids, bits_per_unit: Dict[str, int], awq: bool, batch_size: int = 8,
                   fp_check_layers: Sequence[int] = ()) -> Dict:
    """Q1 (awq=False) / Q2,Q3 (awq=True) group-wise asymmetric quantization with identical quantizer."""
    cfg = model.config
    extra = {}

    def fn(li, layer, stats, ctx):
        if awq and li in fp_check_layers:
            extra[f"L{li:02d}"] = awq_fp_equivalence_check(layer, stats, cfg, ctx["inps"][:2], ctx["kwargs"])
        bits = {n: bits_per_unit[unit_key(li, n)] for n in PROJ_NAMES}
        return awq_quantize_layer(layer, stats, bits, cfg, search=awq)

    reports = layerwise_pipeline(model, calib_ids, fn, propagate="dense", gram=True, batch_size=batch_size)
    per_unit = {}
    alphas = {}
    for li, rep in enumerate(reports):
        for n in PROJ_NAMES:
            per_unit[unit_key(li, n)] = {"bits": rep["bits"][n], "packed_bytes": rep["packed_bytes"][n],
                                         "rel_err": rep["rel_err"][n], "abs_sq_err": rep["abs_err"][n]}
        alphas[f"L{li:02d}"] = rep.get("alpha", {})
    return {"per_unit": per_unit, "awq_alpha": alphas, "awq_fp_equivalence": extra}


# ============================================================================ sensitivity probe (dense)
QUANTILES = [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0]


def _spearman_sample(a: torch.Tensor, b: torch.Tensor, n: int = 1_000_000, seed: int = 6304) -> float:
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, a.numel(), (min(n, a.numel()),), generator=g).to(a.device)
    x, y = a.flatten()[idx].float(), b.flatten()[idx].float()
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()))


@torch.no_grad()
def sensitivity_probe(model, calib_ids, quant_bits=ALLOWED_BITS, sparsities=(0.25, 0.5, 0.75), owl_M=(3, 5, 7),
                      batch_size: int = 8) -> Dict:
    """One dense pass over the unchanged model collecting every pruning / quantization sensitivity statistic.

    Per projection: score distributions (|W| and Wanda), magnitude-vs-Wanda Spearman rho and pruned-set Jaccard,
    isolated (single-projection) layer-output error of magnitude/Wanda pruning, and AWQ-quantizer error per bit.
    Per block: OWL layer-wise outlier ratio (fraction of Wanda scores > M x layer mean), ShortGPT block influence.
    The model is not modified (quantization probes run on a deep copy of each block).
    """
    cfg = model.config
    out = {"units": {}, "blocks": {}}

    def fn(li, layer, stats, ctx):
        layer_scores = []
        for n in PROJ_NAMES:
            m = get_module(layer, n)
            W = m.weight.data
            dout, din = W.shape
            g = INPUT_GROUP[n]
            Sm = pruning_scores(W, "magnitude")
            Sw = pruning_scores(W, "wanda", stats.col_norm(g))
            layer_scores.append(Sw.flatten())
            q = torch.tensor(QUANTILES, device=W.device)
            sub = torch.randperm(Sw.numel(), device=W.device, generator=torch.Generator(device=W.device).manual_seed(li))[:2_000_000]
            r = {"shape": [dout, din],
                 "col_norm_quantiles": torch.quantile(stats.col_norm(g), q).tolist(),
                 "abs_w_quantiles": torch.quantile(Sm.flatten()[sub], q).tolist(),
                 "wanda_quantiles": torch.quantile(Sw.flatten()[sub], q).tolist(),
                 "spearman_mag_wanda": _spearman_sample(Sm, Sw),
                 "prune": {}}
            for M in owl_M:
                r[f"outlier_ratio_M{M}"] = float((Sw > M * Sw.mean()).float().mean())
            for s in sparsities:
                k = int(round(s * din))
                mm = row_mask_from_scores(Sm, k)
                mw = row_mask_from_scores(Sw, k)
                inter = float((mm & mw).sum())
                union = float((mm | mw).sum())
                rec = {"jaccard_mag_wanda": inter / union}
                for meth, mask in (("magnitude", mm), ("wanda", mw)):
                    Wn = W.clone()
                    Wn[mask] = 0
                    e = rel_output_error(W, Wn, stats.gram[g])
                    rec[f"{meth}_rel_err"] = e["rel_err"]
                    rec[f"{meth}_abs_sq_err"] = e["abs_sq_err"]
                    # fraction of removed |W| mass and removed activation-weighted mass
                    rec[f"{meth}_removed_absW_frac"] = float(Sm[mask].sum() / Sm.sum())
                    rec[f"{meth}_removed_wanda_frac"] = float(Sw[mask].sum() / Sw.sum())
                    del Wn
                r["prune"][str(s)] = rec
                del mm, mw
            out["units"][unit_key(li, n)] = r
            del Sm, Sw
        allS = torch.cat(layer_scores)
        blk = {f"owl_outlier_ratio_M{M}": float((allS > M * allS.mean()).float().mean()) for M in owl_M}
        del allS, layer_scores
        # ShortGPT block influence: 1 - E[cos(h_in, h_out)]
        cos_sum, cnt = 0.0, 0
        for x, y in zip(ctx["inps"], ctx["outs"]):
            c = torch.nn.functional.cosine_similarity(x.float(), y.float(), dim=-1)
            cos_sum += float(c.sum())
            cnt += c.numel()
        blk["shortgpt_block_influence"] = 1.0 - cos_sum / cnt
        # quantization sensitivity: AWQ quantizer at each bit width, on a copy of the block
        qrec = {}
        for b in quant_bits:
            Lc = copy.deepcopy(layer)
            rep = awq_quantize_layer(Lc, stats, {n: b for n in PROJ_NAMES}, cfg, search=True)
            qrec[str(b)] = rep
            del Lc
        for n in PROJ_NAMES:
            out["units"][unit_key(li, n)]["quant"] = {str(b): {"rel_err": qrec[str(b)]["rel_err"][n],
                                                               "abs_sq_err": qrec[str(b)]["abs_err"][n],
                                                               "packed_bytes": qrec[str(b)]["packed_bytes"][n]} for b in quant_bits}
        blk["awq_alpha_by_bits"] = {str(b): qrec[str(b)]["alpha"] for b in quant_bits}
        out["blocks"][f"L{li:02d}"] = blk
        return {}

    layerwise_pipeline(model, calib_ids, fn, propagate="dense", gram=True, batch_size=batch_size)
    return out


# ============================================================================ allocation rules
def owl_style_map(values: np.ndarray, target: float, lam: float, higher_is_sensitive: bool = True) -> np.ndarray:
    """OWL mapping: min-max normalise to [0, 2*lam], centre, and subtract from the target sparsity.

    More sensitive (higher value) -> lower sparsity.  Result has mean == target before clipping/rescaling.
    """
    v = np.asarray(values, float)
    if not higher_is_sensitive:
        v = -v
    rng = v.max() - v.min()
    z = (v - v.min()) / rng * 2 * lam if rng > 0 else np.zeros_like(v)
    return target - (z - z.mean())


def exact_zero_allocation(s_units: Dict[str, float], sizes: Dict[str, int], target_sparsity: float,
                          lo: float = S_MIN, hi: float = S_MAX) -> Dict[str, int]:
    """Clip to [lo, hi], shift so the parameter-weighted sparsity equals the target, then integerise.

    Total zeroed eligible weights == round(target * N_eligible) exactly; every unit stays inside
    [lo, hi] up to integer rounding (at most one weight per unit).
    """
    keys = list(s_units)
    s = np.array([s_units[k] for k in keys])
    n = np.array([sizes[k] for k in keys], dtype=np.int64)
    N = int(n.sum())
    target = int(round(target_sparsity * N))
    assert lo * N <= target <= hi * N

    def total(t):
        return float((np.clip(s + t, lo, hi) * n).sum())

    a, b = -2.0, 2.0
    for _ in range(200):
        mid = (a + b) / 2
        if total(mid) < target:
            a = mid
        else:
            b = mid
    sf = np.clip(s + (a + b) / 2, lo, hi)
    raw = sf * n
    z = np.floor(raw).astype(np.int64)
    z = np.minimum(z, np.floor(hi * n).astype(np.int64))
    rem = target - int(z.sum())
    frac = raw - np.floor(raw)
    order = np.argsort(-frac, kind="stable")
    i = 0
    while rem != 0:
        j = order[i % len(order)]
        if rem > 0 and z[j] + 1 <= math.floor(hi * n[j]):
            z[j] += 1
            rem -= 1
        elif rem < 0 and z[j] - 1 >= math.ceil(lo * n[j]):
            z[j] -= 1
            rem += 1
        i += 1
        if i > 10 * len(order):
            raise RuntimeError("cannot meet exact zero budget")
    assert int(z.sum()) == target
    return {k: int(v) for k, v in zip(keys, z)}


def p3_candidate_allocation(design: str, lam: float, target: float, probe: Dict, sizes: Dict[str, int], M: int = 5) -> Dict:
    """Returns {"s_raw": unit->float, "zeros": unit->int, "unit": "block"|"projection"}.

    design 'owl_block'      : sensitivity = OWL outlier ratio of the block's Wanda scores (unit = block)
    design 'wanda_err_proj' : sensitivity = log isolated Wanda layer-output relative error at the target
                              sparsity (unit = individual projection)
    """
    units = list(sizes)
    if design == "owl_block":
        blocks = sorted(probe["blocks"])
        vals = np.array([probe["blocks"][b][f"owl_outlier_ratio_M{M}"] for b in blocks])
        sb = owl_style_map(vals, target, lam, True)
        s_raw = {u: float(sb[blocks.index(u.split(".")[0])]) for u in units}
        unit = "block"
    elif design == "wanda_err_proj":
        key = str(target) if str(target) in probe["units"][units[0]]["prune"] else "0.5"
        vals = np.array([math.log(probe["units"][u]["prune"][key]["wanda_rel_err"]) for u in units])
        su = owl_style_map(vals, target, lam, True)
        s_raw = {u: float(x) for u, x in zip(units, su)}
        unit = "projection"
    elif design == "uniform":
        s_raw = {u: target for u in units}
        unit = "projection"
    else:
        raise ValueError(design)
    zeros = exact_zero_allocation(s_raw, sizes, target)
    return {"design": design, "lambda": lam, "M": M, "unit": unit, "target": target, "s_raw": s_raw, "zeros": zeros,
            "s_final": {u: zeros[u] / sizes[u] for u in units}}


def greedy_bit_allocation(costs: Dict[str, Dict[int, float]], nbytes: Dict[str, Dict[int, int]], budget: int,
                          allowed=ALLOWED_BITS) -> Dict[str, int]:
    """Greedy marginal-benefit knapsack: start every unit at the lowest bit width, repeatedly apply the upgrade
    (to any higher allowed width) with the largest cost reduction per extra byte that still fits the budget."""
    units = sorted(costs)
    bits = {u: min(allowed) for u in units}
    total = sum(nbytes[u][bits[u]] for u in units)
    assert total <= budget, "budget below all-minimum-bit storage"
    while True:
        best = None
        for u in units:
            b0 = bits[u]
            for b1 in allowed:
                if b1 <= b0:
                    continue
                db = nbytes[u][b1] - nbytes[u][b0]
                dc = costs[u][b0] - costs[u][b1]
                if dc <= 0 or total + db > budget:
                    continue
                r = dc / db
                if best is None or r > best[0] + 1e-18:
                    best = (r, u, b1, db)
        if best is None:
            break
        _, u, b1, db = best
        bits[u] = b1
        total += db
    return bits


def q3_candidate_allocation(variant: str, budget_eligible_bytes: int, probe: Dict, sizes: Dict[str, int]) -> Dict:
    """variant 'rel'        : cost = isolated relative layer-output error
               'abs'        : cost = isolated absolute squared output error ||dW X||^2
               'rel_params' : cost = relative error x (unit parameter count / mean parameter count)"""
    units = sorted(sizes)
    mean_n = float(np.mean([sizes[u] for u in units]))
    costs, nb = {}, {}
    for u in units:
        q = probe["units"][u]["quant"]
        costs[u], nb[u] = {}, {}
        for b in ALLOWED_BITS:
            e = q[str(b)]
            if variant == "rel":
                c = e["rel_err"]
            elif variant == "abs":
                c = e["abs_sq_err"]
            elif variant == "rel_params":
                c = e["rel_err"] * sizes[u] / mean_n
            else:
                raise ValueError(variant)
            costs[u][b] = c
            nb[u][b] = packed_tensor_bytes(*probe["units"][u]["shape"], b)
    bits = greedy_bit_allocation(costs, nb, budget_eligible_bytes)
    used = sum(nb[u][bits[u]] for u in units)
    return {"variant": variant, "bits": bits, "eligible_packed_bytes": used, "budget_eligible_bytes": budget_eligible_bytes,
            "avg_bits": float(sum(bits[u] * sizes[u] for u in units) / sum(sizes.values()))}
