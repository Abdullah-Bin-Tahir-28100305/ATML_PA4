"""Offline end-to-end smoke harness.

Replaces the pretrained Qwen checkpoints by tiny random Qwen2 models and the Qwen tokenizer by a byte-level
fake tokenizer with a Qwen-like chat template, and creates a fake locked data directory with the same schema
as ``atml-pa4-datasets`` after ``setup_data.py --public``.  This exercises every script code path on CPU.
It is NOT used for any reported result.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VOCAB = 600
IM_START, IM_END, EOT = 590, 591, 592


class FakeTokenizer:
    """Byte-level tokenizer: id = byte value (0..255) + 300 offset; special tokens 590-592."""

    eos_token_id = IM_END
    pad_token_id = EOT
    eos_token = "<|im_end|>"
    pad_token = "<|endoftext|>"
    padding_side = "right"
    SPECIAL = {"<|im_start|>": IM_START, "<|im_end|>": IM_END, "<|endoftext|>": EOT}
    CHUNK = 1  # characters per token (1 = byte-level; set to 4 for long-context smoke tests)

    def _enc(self, text):
        ids, offs, i = [], [], 0
        while i < len(text):
            hit = None
            for s, t in self.SPECIAL.items():
                if text.startswith(s, i):
                    hit = (s, t)
                    break
            if hit:
                ids.append(hit[1]); offs.append((i, i + len(hit[0]))); i += len(hit[0]); continue
            j = i + 1
            while j < len(text) and j - i < self.CHUNK and not any(text.startswith(s, j) for s in self.SPECIAL):
                j += 1
            chunk = text[i:j]
            ids.append(300 + (sum(chunk.encode("utf8")) % 256) if len(chunk) > 1 else 300 + (ord(chunk) % 256))
            offs.append((i, j))
            i = j
        return ids, offs

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, **kw):
        if isinstance(text, list):
            return {"input_ids": [self._enc(t)[0] for t in text]}
        ids, offs = self._enc(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def encode(self, text, add_special_tokens=False):
        return self._enc(text)[0]

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.SPECIAL.items()}
        out = []
        for i in ids:
            i = int(i)
            if i in inv:
                if not skip_special_tokens:
                    out.append(inv[i])
            elif 300 <= i < 556:
                out.append(chr(i - 300) if i - 300 < 128 else "?")
            else:
                out.append("#" if not skip_special_tokens else "")
        return "".join(out)

    def batch_decode(self, seqs, skip_special_tokens=False):
        return [self.decode(s, skip_special_tokens) for s in seqs]

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL.get(t, 0)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_tensors=None, **kw):
        s = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        for m in messages:
            s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            s += "<|im_start|>assistant\n"
        if not tokenize:
            return s
        ids = self.encode(s)
        if return_tensors == "pt":
            return torch.tensor([ids])
        return ids


def tiny_qwen(seed=0, layers=2, hidden=256, inter=384, heads=4, kv=2, tie=True, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, max_position_embeddings=16384,
                      tie_word_embeddings=tie, eos_token_id=IM_END, bos_token_id=EOT)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.06)
    return m.to(dtype).eval()


def write_gz(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def make_fake_data(root: Path, real_data: Path):
    """Fake public_locked files + copies of the real bundled (synthetic) data files."""
    rng = random.Random(0)
    (root / "data").mkdir(parents=True, exist_ok=True)
    json.dump({"repos": {}, "revisions": {"model_base": "fake", "model_target": "fake", "model_draft": "fake",
                                          "c4": "x", "wikitext": "x", "hellaswag": "x", "gsm8k": "x"}},
              open(root / "data" / "local_source_revisions.json", "w"))
    pl = root / "data" / "public_locked"
    calib = [{"source_row": i, "token_offset": 0, "token_ids": [rng.randrange(300, 420) for _ in range(512)]} for i in range(160)]
    write_gz(pl / "c4_calibration_locked.jsonl.gz", calib[:128])
    write_gz(pl / "c4_development_locked.jsonl.gz", calib[128:])
    for name in ("wikitext2_test_windows_locked.jsonl.gz", "c4_validation_windows_locked.jsonl.gz"):
        rows, scored, i = [], 0, 0
        while scored < 50000:
            L = min(rng.choice([512, 300, 120, 512]), 50000 - scored + 1)
            n = L - 1
            rows.append({"source": name, "source_row": i, "token_offset": 0, "token_ids": [rng.randrange(300, 420) for _ in range(L)],
                         "score_target_offsets": [1, n + 1], "scored_tokens": n})
            scored += n; i += 1
        write_gz(pl / name, rows)
    hs = []
    for o in range(2000):
        hs.append({"order": o, "source_row_index": o, "example": {"ind": o, "activity_label": "Cooking", "ctx_a": f"A man cuts {o} onions.",
                   "ctx_b": "he then", "endings": [f"cooks them [title] well {k}." for k in range(4)], "label": str(o % 4)}})
    write_gz(pl / "hellaswag_val_locked.jsonl.gz", hs)
    gtrain = [{"order": o, "source_row_index": o, "example": {"question": f"Tom has {o} apples and buys 3 more. How many?", "answer": f"... #### {o + 3}"}} for o in range(500)]
    gtest = [{"order": o, "source_row_index": o, "example": {"question": f"Ann has {o} pens and loses 1. How many?", "answer": f"... #### {o - 1}"}} for o in range(60)]
    write_gz(pl / "gsm8k_train_locked.jsonl.gz", gtrain)
    write_gz(pl / "gsm8k_test_locked.jsonl.gz", gtest)
    # copy real bundled synthetic data
    import shutil

    for sub in ("mqar", "kv_retrieval", "short_form", "public_manifests"):
        shutil.copytree(real_data / "data" / sub, root / "data" / sub, dirs_exist_ok=True)
    shutil.copytree(real_data / "scripts", root / "scripts", dirs_exist_ok=True)


def install(tmp: Path, real_data: Path, model_factory=None):
    """Point the code at fake data/results and monkeypatch model/tokenizer loading."""
    make_fake_data(tmp / "data_repo", real_data)
    os.environ["PA4_DATA"] = str(tmp / "data_repo")
    os.environ["PA4_RESULTS"] = str(tmp / "results")
    os.environ["PA4_SMOKE"] = "1"
    import pa4.hf as H

    sizes = {"Qwen/Qwen2.5-1.5B": dict(seed=0), "Qwen/Qwen2.5-1.5B-Instruct": dict(seed=1, layers=3),
             "Qwen/Qwen2.5-0.5B-Instruct": dict(seed=2, layers=2, hidden=128, inter=256, heads=2, kv=1)}

    def load_model(name, dtype=None, device="cpu", attn="sdpa"):
        if name in sizes:
            return tiny_qwen(**sizes[name])
        from transformers import AutoModelForCausalLM  # locally saved (merged) checkpoint

        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()

    H.load_model = load_model
    H.load_tokenizer = lambda name: FakeTokenizer()
    H.model_revision = lambda name: "fake"
    return tmp
