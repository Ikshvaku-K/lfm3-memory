"""Embedding encoders used by the memory store (sentence-transformers, run on MPS when available)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

ENCODERS = {
    # Liquid AI's retrieval embedder (LFM Open License v1.0); trained with query/document prompts
    "lfm2.5-embedding-350m": {"id": "LiquidAI/LFM2.5-Embedding-350M", "query": {"prompt_name": "query"},
                              "doc": {"prompt_name": "document"}, "trust_remote_code": True},
    # BAAI/bge-small-en-v1.5 (MIT), with its recommended query instruction
    "bge-small-en-v1.5": {"id": "BAAI/bge-small-en-v1.5",
                          "query": {"prompt": "Represent this sentence for searching relevant passages: "},
                          "doc": {}, "trust_remote_code": False},
}


class STEncoder:
    def __init__(self, name: str, device: str | None = None, batch_size: int = 64):
        import torch
        from sentence_transformers import SentenceTransformer

        spec = ENCODERS[name]
        self.name, self.spec, self.batch_size = name, spec, batch_size
        device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SentenceTransformer(spec["id"], device=device, trust_remote_code=spec["trust_remote_code"])
        if spec["id"].startswith("LiquidAI/LFM2"):
            _accept_seq_idx()

    def _enc(self, texts: Sequence[str], kw: dict) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False, **kw).astype(np.float32)

    def queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._enc(texts, self.spec["query"])

    def docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._enc(texts, self.spec["doc"])


def _accept_seq_idx() -> None:
    """LFM2.5-Embedding's remote code replaces Lfm2ShortConv.slow_forward with a non-causal version whose
    signature predates the `seq_idx` argument that transformers 5.20 passes (for packed sequences only).
    Accept and drop it; packing is never used here, so it is always None."""
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

    fn = Lfm2ShortConv.slow_forward
    if getattr(fn, "_drops_seq_idx", False):
        return

    def slow_forward(self, *args, seq_idx=None, **kwargs):
        if seq_idx is not None:
            raise ValueError("packed sequences (seq_idx) are not supported by the bidirectional patch")
        return fn(self, *args, **kwargs)

    slow_forward._drops_seq_idx = True
    Lfm2ShortConv.slow_forward = slow_forward
