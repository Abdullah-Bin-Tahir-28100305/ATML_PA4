"""CPU unit tests for Task 1 primitives using a tiny random Qwen2 model (no downloads)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4 import t1_compress as C
from pa4 import t1_methods as M
from pa4 import t1_eval as E


def tiny_model(seed=0, tie=True, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=500, hidden_size=256, intermediate_size=384, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=tie, attn_implementation="sdpa")
    m = Qwen2ForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():  # random init is tiny; scale so activations are informative
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.05)
        for l in m.model.layers:
            l.self_attn.q_proj.bias.normal_(0, 0.1)
            l.self_attn.v_proj.bias.normal_(0, 0.1)
    return m


class T1(unittest.TestCase):
    def setUp(self):
        self.m = tiny_model()
        self.ids = torch.randint(0, 500, (6, 64), generator=torch.Generator().manual_seed(1))

    def test_enumeration_and_ties(self):
        el = C.eligible_linears(self.m)
        self.assertEqual(len(el), 14)
        acc = C.parameter_accounting(self.m)
        self.assertTrue(acc["tied_lm_head_embedding"])
        total_unique = sum(p.numel() for p in self.m.parameters())  # parameters() de-duplicates tied tensors
        self.assertEqual(acc["n_eligible"] + acc["n_excluded_unique"], total_unique)

    def test_pack_roundtrip_and_bytes(self):
        for b in (2, 3, 4, 8):
            W = torch.randn(64, 384)
            deq, nb = C.quantize_and_pack(W, b)
            self.assertEqual(nb, 64 * math.ceil(384 * b / 8) + 64 * 3 * 3)
            q, s, z = C.quantize_groups(W, b)
            self.assertTrue(int(q.max()) <= 2 ** b - 1)
            # error bounded by one step (half-step rounding + zero-point rounding at the range edge)
            step = s.float().repeat_interleave(128, 1)
            self.assertTrue(((W - deq).abs() <= 1.0 * step + 1e-6).all())

    def test_pipeline_reproduces_model(self):
        ref = self.m.model(self.ids).last_hidden_state
        inps, kw = C.capture_first_layer_inputs(self.m, self.ids, 3, "cpu")
        for layer in self.m.model.layers:
            inps = C.run_layer(layer, inps, kw)
        out = self.m.model.norm(torch.cat(inps))
        self.assertLess(float((out - ref).abs().max()), 1e-4)

    def test_gram_error_matches_direct(self):
        inps, kw = C.capture_first_layer_inputs(self.m, self.ids, 3, "cpu")
        layer = self.m.model.layers[0]
        st = C.collect_layer_stats(layer, inps, kw)
        X = torch.cat([x.reshape(-1, x.shape[-1]) for x in inps]).float()
        W = layer.self_attn.q_proj.weight.data
        W2 = C.fake_quant(W, 3)
        e = C.rel_output_error(W, W2, st.gram["attn_in"])
        h = layer.input_layernorm(X)
        direct = float(((h @ (W - W2).T) ** 2).sum() / ((h @ W.T) ** 2).sum())
        self.assertAlmostEqual(e["rel_err"], direct, delta=1e-4 * max(direct, 1e-9) + 1e-7)

    def test_awq_fold_equivalence_and_error_accounting(self):
        inps, kw = C.capture_first_layer_inputs(self.m, self.ids, 3, "cpu")
        layer = self.m.model.layers[0]
        st = C.collect_layer_stats(layer, inps, kw)
        chk = C.awq_fp_equivalence_check(layer, st, self.m.config, inps, kw, alpha=0.7)
        self.assertLess(chk["rel_sq_err_block_output"], 1e-10)
        # Gram-measured effective error must match a direct measurement on the folded, quantized block
        import copy

        L2 = copy.deepcopy(layer)
        rep = C.awq_quantize_layer(L2, st, {n: 4 for n in C.PROJ_NAMES}, self.m.config, search=True)
        X = torch.cat([x.reshape(-1, x.shape[-1]) for x in inps]).float()
        h_ref = layer.input_layernorm(X)
        h_new = L2.input_layernorm(X)
        # q_proj: compare outputs of folded-quantized q vs original q on the same block input
        d = float(((L2.self_attn.q_proj(h_new) - layer.self_attn.q_proj(h_ref)) ** 2).sum())
        r = float((layer.self_attn.q_proj(h_ref) - layer.self_attn.q_proj.bias) .pow(2).sum())
        self.assertAlmostEqual(rep["rel_err"]["q_proj"], d / r, delta=1e-3 * d / r + 1e-9)

    def test_awq_never_worse_than_rtn_on_calibration(self):
        inps, kw = C.capture_first_layer_inputs(self.m, self.ids, 3, "cpu")
        layer = self.m.model.layers[1]
        st = C.collect_layer_stats(layer, inps, kw)
        import copy

        r_awq = C.awq_quantize_layer(copy.deepcopy(layer), st, {n: 3 for n in C.PROJ_NAMES}, self.m.config, search=True)
        r_rtn = C.awq_quantize_layer(copy.deepcopy(layer), st, {n: 3 for n in C.PROJ_NAMES}, self.m.config, search=False)
        for g, members in (("qkv", ["q_proj", "k_proj", "v_proj"]), ("gate_up", ["gate_proj", "up_proj"])):
            self.assertLessEqual(r_awq["awq_loss"][g], sum(r_rtn["abs_err"][n] for n in members) * (1 + 1e-6))

    def test_pruning_exact_counts(self):
        m = tiny_model()
        rep = M.prune_model(m, self.ids, "wanda", uniform_sparsity=0.5, batch_size=3)
        for u, r in rep.items():
            self.assertEqual(r["zeros"], r["numel"] // 2)
        m = tiny_model()
        rep = M.prune_model(m, self.ids, "wanda", nm=True, batch_size=3)
        W = m.model.layers[0].mlp.down_proj.weight.data
        self.assertTrue(((W.reshape(W.shape[0], -1, 4) == 0).sum(-1) >= 2).all())

    def test_exact_allocation(self):
        sizes = {f"u{i}": n for i, n in enumerate([1000, 5000, 300, 7000, 1234])}
        s = {"u0": 0.9, "u1": 0.3, "u2": 0.05, "u3": 0.6, "u4": 0.5}
        for t in (0.5, 0.75):
            z = M.exact_zero_allocation(s, sizes, t)
            self.assertEqual(sum(z.values()), round(t * sum(sizes.values())))
            for k in z:
                self.assertTrue(0.10 * sizes[k] - 1 <= z[k] <= 0.85 * sizes[k] + 1)
        m = tiny_model()
        sh = M.unit_shapes(m)
        sz = {u: a * b for u, (a, b) in sh.items()}
        alloc = M.exact_zero_allocation({u: 0.3 + 0.4 * (i % 2) for i, u in enumerate(sz)}, sz, 0.5)
        rep = M.prune_model(m, self.ids, "wanda", zeros_per_unit=alloc, batch_size=3)
        self.assertEqual(sum(r["zeros"] for r in rep.values()), round(0.5 * sum(sz.values())))

    def test_greedy_bits_budget(self):
        costs = {"a": {2: 10, 3: 5, 4: 2, 8: 0.1}, "b": {2: 3, 3: 2, 4: 1, 8: 0.5}}
        nb = {u: {b: 100 * b for b in (2, 3, 4, 8)} for u in costs}
        bits = M.greedy_bit_allocation(costs, nb, 800)
        self.assertLessEqual(sum(nb[u][bits[u]] for u in bits), 800)

    def test_ppl_eval_matches_manual(self):
        windows = [{"token_ids": self.ids[i, :n + 1].tolist(), "score_target_offsets": [1, n + 1], "scored_tokens": n}
                   for i, n in enumerate([63, 40, 10, 63, 5, 30])]
        r = E.eval_ppl(self.m, windows, batch_size=4)
        tot = 0.0
        for w in windows:
            x = torch.tensor([w["token_ids"]])
            out = self.m(x, labels=x)
            tot += float(out.loss) * (len(w["token_ids"]) - 1)
        self.assertAlmostEqual(r["mean_nll"], tot / r["N_scored_tokens"], places=4)

    def test_probe_runs(self):
        p = M.sensitivity_probe(self.m, self.ids, quant_bits=(2, 4), batch_size=3)
        self.assertEqual(len(p["units"]), 14)
        sizes = {u: a * b for u, (a, b) in M.unit_shapes(self.m).items()}
        for d in ("owl_block", "wanda_err_proj"):
            a = M.p3_candidate_allocation(d, 0.08, 0.5, p, sizes)
            self.assertEqual(sum(a["zeros"].values()), round(0.5 * sum(sizes.values())))


if __name__ == "__main__":
    unittest.main()
