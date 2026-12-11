import argparse
import json

import httpx
import numpy as np
import pytest

from memsearch.retrieval.client import RetrieverClient
from memsearch.retrieval.corpus import Corpus, parse_passage
from memsearch.retrieval.retrievers import BM25Retriever
from memsearch.retrieval.server import create_app
from memsearch.retrieval.toy import TOY_PASSAGES


def test_corpus_random_access(tmp_path):
    p = tmp_path / "c.jsonl"
    rows = [{"id": str(i), "contents": f'"Title {i}"\nbody of passage {i}'} for i in range(50)]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    c = Corpus(str(p))
    assert len(c) == 50 and c.get(37) == {"id": "37", "title": "Title 37", "text": "body of passage 37"}
    assert Corpus(str(p)).get(3)["title"] == "Title 3"  # second open goes through the cached offsets
    assert parse_passage({"id": 1, "title": "T", "text": "x"})["title"] == "T"


async def test_server_batches_and_client_caches():
    calls = []

    class Counting(BM25Retriever):
        def search(self, queries, topk=3):
            calls.append(len(queries))
            return super().search(queries, topk)

    app = create_app(Counting(passages=TOY_PASSAGES), max_wait_ms=30)
    async with app.router.lifespan_context(app):
        client = RetrieverClient("http://test")
        client._client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        import asyncio

        qs = [f"{p['title']} town region" for p in TOY_PASSAGES[4:12]]
        res = await asyncio.gather(*(client.search([q], 3) for q in qs))
        assert all(len(r[0]) == 3 for r in res)
        assert res[0][0][0]["title"] == TOY_PASSAGES[4]["title"]
        assert max(calls) > 1  # concurrent single-query requests were merged into one batch
        n = len(calls)
        await client.search([qs[0]], 3)
        assert len(calls) == n  # served from the client cache
        await client.aclose()


def test_flat_to_ivf_conversion_and_dense_search(tmp_path, monkeypatch):
    faiss = pytest.importorskip("faiss")
    from memsearch.retrieval import build_index, retrievers

    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(2000, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    flat = faiss.IndexFlatIP(32)
    flat.add(vecs)
    faiss.write_index(flat, str(tmp_path / "flat.index"))
    build_index.convert(argparse.Namespace(src=str(tmp_path / "flat.index"), out=str(tmp_path / "ivf.index"),
                                           factory="IVF16,SQ8", train_size=2000, chunk=500))
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("\n".join(json.dumps({"id": str(i), "contents": f'"T{i}"\ntext {i}'}) for i in range(2000)))

    class FakeEncoder:
        def __init__(self, *a, **k):
            pass

        def encode(self, texts, is_query, **k):
            return np.stack([vecs[int(t)] for t in texts])

    monkeypatch.setattr(retrievers, "E5Encoder", FakeEncoder)
    r = retrievers.DenseRetriever(str(tmp_path / "ivf.index"), str(corpus), nprobe=16)
    out = r.search(["7", "1234"], topk=3)
    assert out[0][0]["id"] == "7" and out[1][0]["title"] == "T1234"
