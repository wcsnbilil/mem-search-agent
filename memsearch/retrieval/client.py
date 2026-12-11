"""Async client of the retrieval service, with retries and a small LRU cache.

缓存的意义：GRPO 里同一道题要采样 n 条轨迹，第一步的 query 高度重复，缓存能省掉大量请求。
"""

from __future__ import annotations

import asyncio
import random
from collections import OrderedDict
from typing import Any

import httpx


class RetrieverClient:
    def __init__(self, url: str, timeout: float = 60.0, max_retries: int = 5, cache_size: int = 50000):
        self.url = url.rstrip("/")
        if not self.url.endswith("/retrieve"):
            self.url += "/retrieve"
        self.timeout, self.max_retries = timeout, max_retries
        self.cache: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
        self.cache_size = cache_size
        self._client: httpx.AsyncClient | None = None

    async def search(self, queries: list[str], topk: int = 3) -> list[list[dict[str, Any]]]:
        missing = [q for q in dict.fromkeys(queries) if (q, topk) not in self.cache]
        if missing:
            for q, docs in zip(missing, await self._request(missing, topk)):
                self.cache[(q, topk)] = docs
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        return [self.cache[(q, topk)] for q in queries]

    async def _request(self, queries: list[str], topk: int) -> list[list[dict[str, Any]]]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = await self._client.post(self.url, json={"queries": queries, "topk": topk})
                r.raise_for_status()
                return r.json()["result"]
            except Exception as e:  # noqa: BLE001
                last = e
                await asyncio.sleep(min(2**attempt, 10) + random.random())
        raise RuntimeError(f"retrieval request failed after {self.max_retries} retries: {last}")

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class LocalRetriever:
    """Wrap an in-process retriever object behind the same async interface (tests, toy runs)."""

    def __init__(self, retriever: Any):
        self.retriever = retriever

    async def search(self, queries: list[str], topk: int = 3) -> list[list[dict[str, Any]]]:
        return self.retriever.search(queries, topk)

    async def aclose(self) -> None:
        return None


def build_retriever_client(url: str) -> Any:
    """url == "toy" gives the built-in toy corpus with BM25 (no server needed)."""
    if url == "toy":
        from memsearch.retrieval.retrievers import BM25Retriever
        from memsearch.retrieval.toy import TOY_PASSAGES

        return LocalRetriever(BM25Retriever(passages=TOY_PASSAGES))
    return RetrieverClient(url)
