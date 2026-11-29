"""Hugging Face loading helpers pinned to the revisions recorded by the course data script."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from .common import data_root, load_json

MODEL_KEYS = {
    "Qwen/Qwen2.5-1.5B": "model_base",
    "Qwen/Qwen2.5-1.5B-Instruct": "model_target",
    "Qwen/Qwen2.5-0.5B-Instruct": "model_draft",
}


def revisions() -> Dict[str, str]:
    f = data_root() / "data" / "local_source_revisions.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run `python scripts/setup_data.py --public` in the data repo first")
    return load_json(f)["revisions"]


def model_revision(name: str) -> Optional[str]:
    try:
        return revisions().get(MODEL_KEYS[name])
    except (FileNotFoundError, KeyError):
        return None


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, revision=model_revision(name), use_fast=True)


def load_model(name: str, dtype=None, device="cuda", attn="sdpa"):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = dtype or torch.float16
    m = AutoModelForCausalLM.from_pretrained(name, revision=model_revision(name), torch_dtype=dtype,
                                             attn_implementation=attn)
    return m.to(device).eval()


def model_record(model, name: str) -> dict:
    cfg = model.config
    return {"name": name, "revision": model_revision(name), "dtype": str(next(model.parameters()).dtype),
            "attn_implementation": getattr(cfg, "_attn_implementation", None),
            "num_hidden_layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size,
            "num_attention_heads": cfg.num_attention_heads, "num_key_value_heads": cfg.num_key_value_heads,
            "vocab_size": cfg.vocab_size, "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None)}
