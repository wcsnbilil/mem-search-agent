"""Retriever backends: dense (E5 + FAISS) for real runs, BM25 for CPU smoke tests."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from memsearch.retrieval.corpus import Corpus, iter_corpus

_TOKEN = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> list[str]:
    return _TOKEN.findall(s.lower())


class BM25Retriever:
    """Tiny in-memory BM25. Only for toy corpora / tests, never for the 21M-passage wiki."""

    def __init__(self, corpus_path: str | None = None, passages: list[dict[str, Any]] | None = None):
        from rank_bm25 import BM25Okapi

        self.passages = passages if passages is not None else list(iter_corpus(corpus_path))
        self.bm25 = BM25Okapi([_tok(p["title"] + " " + p["text"]) for p in self.passages])

    def search(self, queries: list[str], topk: int = 3) -> list[list[dict[str, Any]]]:
        """Returns the top-k passages for each query; passages with a zero score are dropped."""
        out = []
        for q in queries:
            scores = self.bm25.get_scores(_tok(q))
            idx = np.argsort(-scores)[:topk]
            out.append([{**self.passages[i], "score": float(scores[i])} for i in idx if scores[i] > 0])
        return out


class E5Encoder:
    """E5 text encoder.

    E5 expects a "query: " prefix on queries and a "passage: " prefix on documents.
    Embeddings are mean-pooled and L2-normalized. A missing prefix is the most common cause
    of poor E5 retrieval quality.
    """

    def __init__(self, model_path: str = "intfloat/e5-base-v2", device: str | None = None, fp16: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device).eval()
        if fp16 and self.device.startswith("cuda"):
            self.model = self.model.half()

    def encode(self, texts: list[str], is_query: bool, batch_size: int = 256, max_length: int = 256) -> np.ndarray:
        """Encodes texts into L2-normalized embeddings.

        Args:
            texts: Texts to encode, without the E5 prefix.
            is_query: True for queries, False for passages; selects the prefix.
            batch_size: Encoding batch size.
            max_length: Token truncation length.

        Returns:
            A float32 array of shape (len(texts), dim).
        """
        torch = self.torch
        prefix = "query: " if is_query else "passage: "
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = [prefix + t for t in texts[i : i + batch_size]]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                emb = torch.nn.functional.normalize(emb.float(), dim=-1)
                chunks.append(emb.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)


class DenseRetriever:
    """Dense retriever: E5 query encoder plus a FAISS inner-product index."""
    def __init__(
        self,
        index_path: str,
        corpus_path: str,
        model_path: str = "intfloat/e5-base-v2",
        nprobe: int = 64,
        faiss_gpu: bool = False,
        device: str | None = None,
    ):
        import faiss

        self.corpus = Corpus(corpus_path)
        self.index = faiss.read_index(index_path)
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe
        if faiss_gpu:  # needs faiss-gpu; a Flat index over wiki-18 needs ~64GB of GPU memory in total
            co = faiss.GpuMultipleClonerOptions()
            co.shard, co.useFloat16 = True, True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)
        assert self.index.ntotal == len(self.corpus), (
            f"index has {self.index.ntotal} vectors but corpus has {len(self.corpus)} passages"
        )
        self.encoder = E5Encoder(model_path, device=device)

    def search(self, queries: list[str], topk: int = 3) -> list[list[dict[str, Any]]]:
        """Returns the top-k passages for each query."""
        emb = self.encoder.encode(queries, is_query=True)
        scores, ids = self.index.search(emb, topk)
        return [
            [{**self.corpus.get(int(i)), "score": float(s)} for s, i in zip(srow, irow) if i >= 0]
            for srow, irow in zip(scores, ids)
        ]
