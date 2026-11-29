"""Exact speculative sampler tests (CPU). The full 100,000-sample chi-square runs in scripts/task3.py --stage sampler_tests."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4 import t3_spec as S
from tests.smoke_harness import tiny_qwen

P = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]])
Q = torch.tensor([[0.2, 0.2, 0.6], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2]])


def run_markov(n, gamma, mode="correct", eos=None, seed=6304, length=3):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        st = S.speculative_generate(S.MarkovState(P), S.MarkovState(Q), [0], gamma, length, [eos] if eos is not None else [], g, residual_mode=mode)
        out.append(tuple(st.tokens))
    return out


class SpecTests(unittest.TestCase):
    def test_chi_square_small(self):
        probs = S.markov_joint(0, P, 3)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)
        r = S.chi_square_test(run_markov(20000, 2), probs)
        self.assertGreater(r["p_value"], 0.01)
        bad = S.chi_square_test(run_markov(20000, 2, "p"), probs)
        self.assertLess(bad["p_value"], 0.01)

    def test_eos_and_truncation(self):
        probs = S.markov_joint(0, P, 3, eos=2)
        samples = run_markov(20000, 4, eos=2)
        self.assertTrue(all(len(s) <= 3 for s in samples))
        self.assertTrue(all(2 not in s[:-1] for s in samples))
        r = S.chi_square_test(samples, probs)
        self.assertGreater(r["p_value"], 0.01)

    def test_identical_models_always_accept_and_rollback(self):
        m = tiny_qwen(seed=5, layers=2)
        g = torch.Generator().manual_seed(1)
        prompt = list(range(300, 330))
        for gamma in (1, 3, 5):
            st = S.speculative_generate(S.HFState(m), S.HFState(m), prompt, gamma, 23, [], g)
            s = st.summary()
            self.assertEqual(s["accepted"], s["proposed"])  # p == q exactly only if both caches are correct
            self.assertEqual(st.fully_accepted_rounds, st.rounds - st.one_token_rounds)
            self.assertEqual(len(st.tokens), 23)
            self.assertLessEqual(st.target_passes, -(-23 // (gamma + 1)) + 1)

    def test_rollback_with_rejections_matches_fresh_forward(self):
        tgt, dr = tiny_qwen(seed=5, layers=2), tiny_qwen(seed=9, layers=2)
        g = torch.Generator().manual_seed(2)
        prompt = list(range(300, 320))
        T, D = S.HFState(tgt), S.HFState(dr)
        st = S.speculative_generate(T, D, prompt, 4, 30, [], g)
        self.assertGreater(st.residual_tokens, 0)
        seq = prompt + st.tokens
        # after the loop the target cache holds seq[:-1]; its next distribution must equal a fresh forward pass
        self.assertEqual(T.length, len(seq) - 1)
        p_cache = T.extend([seq[-1]])[-1]
        fresh = torch.softmax(tgt(torch.tensor([seq])).logits[0, -1].float(), -1)
        self.assertLess(float((p_cache - fresh).abs().max()), 1e-5)
        # draft cache must be a prefix of seq
        n = D.length
        p_d = D.extend(seq[n:])[-1]
        fresh_d = torch.softmax(dr(torch.tensor([seq])).logits[0, -1].float(), -1)
        self.assertLess(float((p_d - fresh_d).abs().max()), 1e-5)

    def test_eos_stops_hf(self):
        m = tiny_qwen(seed=5, layers=2)
        g = torch.Generator().manual_seed(3)
        st = S.speculative_generate(S.HFState(m), S.HFState(tiny_qwen(seed=7)), list(range(300, 310)), 4, 200,
                                    list(range(300, 600)), g)  # almost every token is "EOS"
        self.assertEqual(st.stop, "eos")
        self.assertTrue(st.tokens[-1] in range(300, 600))
        self.assertTrue(all(t not in range(300, 600) for t in st.tokens[:-1]))

    def test_target_only(self):
        m = tiny_qwen(seed=5, layers=2)
        g = torch.Generator().manual_seed(4)
        st = S.target_only_generate(S.HFState(m), list(range(300, 310)), 17, [], g)
        self.assertEqual(len(st.tokens), 17)
        self.assertEqual(st.target_passes, 17)


if __name__ == "__main__":
    unittest.main()
