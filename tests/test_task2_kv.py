"""CPU tests for Task 2C cache editing, scoring and packing (tiny random Qwen2, no downloads)."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.smoke_harness import tiny_qwen
from pa4 import t2_kv as K


class KVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tiny_qwen(seed=3, layers=2, hidden=256, inter=384, heads=4, kv=2)
        g = torch.Generator().manual_seed(0)
        cls.ids = torch.randint(0, 590, (300,), generator=g).tolist()
        cls.Lc = 260
        cls.shape = K.KVShape(2, 2, 64)

    def test_split_prefill_equivalence(self):
        full = self.m(torch.tensor([self.ids])).logits[0]
        cache, lg = K.prefill(self.m, self.ids[:self.Lc], logits_to_keep=0)  # 0 = all positions
        lg2 = K.forward_tokens(self.m, cache, self.ids[self.Lc:], self.Lc)[0]
        self.assertLess(float((torch.cat([lg[0], lg2]) - full).abs().max()), 1e-4)

    def test_full_retention_and_eviction_equals_mask(self):
        cache, _ = K.prefill(self.m, self.ids[:self.Lc])
        full = self.m(torch.tensor([self.ids])).logits[0, self.Lc:]
        # 100% retention through the eviction code path (index_select with all indices)
        idx = torch.arange(self.Lc)
        c2 = K.cache_from_tensors([(k.index_select(2, idx), v.index_select(2, idx)) for k, v in K.cache_tensors(cache)])
        lg = K.forward_tokens(self.m, c2, self.ids[self.Lc:], self.Lc)[0]
        self.assertLess(float((lg - full).abs().max()), 1e-4)
        # eviction of a random subset == full forward with those keys masked (positions preserved)
        keep = torch.tensor(sorted(set(range(8)) | set(range(self.Lc - 64, self.Lc)) | set(range(20, 150, 3))))
        c3 = K.cache_from_tensors([(k.index_select(2, keep), v.index_select(2, keep)) for k, v in K.cache_tensors(cache)])
        lg3 = K.forward_tokens(self.m, c3, self.ids[self.Lc:], self.Lc)[0]
        T = len(self.ids)
        allow = torch.tril(torch.ones(T, T, dtype=torch.bool))
        evicted = torch.ones(self.Lc, dtype=torch.bool)
        evicted[keep] = False
        allow[self.Lc:, :self.Lc] &= ~evicted[None, :]  # eviction happens after full prefill
        mask4 = torch.zeros(1, 1, T, T).masked_fill(~allow, float("-inf"))
        ref = self.m(torch.tensor([self.ids]), attention_mask=mask4).logits[0, self.Lc:]
        self.assertLess(float((lg3 - ref).abs().max()), 1e-4)
        # greedy continuation after eviction continues consistently (physical positions)
        out, first = K.greedy_generate(self.m, K.clone_cache(c3), self.ids[self.Lc:], self.Lc, 5, [-1])
        self.assertEqual(out[0], int(lg3[-1].argmax()))

    def test_importance_matches_eager_attention(self):
        cache, _ = K.prefill(self.m, self.ids[:self.Lc])
        imp, _ = K.question_importance(self.m, cache, self.ids[self.Lc:], self.Lc, pool=1)
        self.assertEqual(K.phys_len(cache), self.Lc)  # cropped back
        self.m.config._attn_implementation = "eager"
        out = self.m(torch.tensor([self.ids]), output_attentions=True)
        self.m.config._attn_implementation = "sdpa"
        ref = sum(a[0, :, self.Lc:, :self.Lc].sum((0, 1)) for a in out.attentions)
        self.assertLess(float((imp - ref).abs().max() / ref.abs().max()), 1e-4)

    def test_pack_bytes_and_roundtrip(self):
        cache, _ = K.prefill(self.m, self.ids[:self.Lc])
        for layout in ("channelK_tokenV", "tokenK_tokenV"):
            packed = [K.pack_layer(k, v, 4, layout) for k, v in K.cache_tensors(cache)]
            self.assertEqual(K.serialized_bytes(packed), self.shape.M_b(self.Lc, 4))
            for p, (k, v) in zip(packed, K.cache_tensors(cache)):
                kk, vv = K.unpack_layer(p, 4, layout, dtype=k.dtype)
                fk = (K.quant_channelwise if layout == "channelK_tokenV" else K.quant_tokenwise)(k[:, :, :256], 4)[3]
                self.assertTrue(torch.allclose(kk[:, :, :256], fk, atol=1e-6))
                self.assertTrue(torch.equal(kk[:, :, 256:], k[:, :, 256:].half().to(k.dtype)))
        for b in (2, 4):
            q = torch.randint(0, 2 ** b, (3, 5, 64), dtype=torch.uint8)
            self.assertTrue(torch.equal(K.unpack_nbit(K.pack_nbit(q, b), b), q))

    def test_policies_budget(self):
        g = torch.Generator().manual_seed(1)
        ids = torch.randint(0, 590, (1130,), generator=g).tolist()
        Lc = 1100
        cache, _ = K.prefill(self.m, ids[:Lc])
        budget = self.shape.M_b(Lc, 4)
        imp, _ = K.question_importance(self.m, cache, ids[Lc:], Lc)
        for name in ("evict_sink_recent", "evict_question", "int4_tokenwise", "int4_channelK_tokenV", "hybrid_q_int2"):
            c, info, after = K.apply_policy(name, cache, Lc, self.shape, budget, imp)
            self.assertTrue(info["bytes"] <= budget, name)
            out, _ = K.greedy_generate(self.m, c, ids[Lc:], Lc, 70, [-1], after_append=after() if after else None)
            self.assertEqual(len(out), 70)
            if after is not None:  # streaming quantization of newly completed blocks happened
                self.assertEqual(K.phys_len(c) // 64 * 64, (Lc + 30 + 69) // 64 * 64)
        self.assertEqual(K.phys_len(cache), Lc)  # source cache untouched


if __name__ == "__main__":
    unittest.main()
