"""Retrieval HTTP service with dynamic micro-batching.

    python -m memsearch.retrieval.server --backend dense --index-path ... --corpus-path ... --port 8000
    python -m memsearch.retrieval.server --backend bm25 --corpus-path toy   # CPU 测试

为什么要做动态批处理：RL rollout 时几百条轨迹并发，每条每次只发 1 个 query。
如果来一个编码一个，GPU 上全是 batch=1 的小请求，吞吐很差。
这里把 10ms 内到达的请求攒成一批，一次编码、一次 FAISS 检索，再把结果分发回去。

接口：POST /retrieve {"queries": ["..."], "topk": 3} -> {"result": [[{"id","title","text","score"}, ...], ...]}
"""

import argparse
import asyncio
from typing import Any


class MicroBatcher:
    def __init__(self, retriever: Any, max_batch: int = 128, max_wait_ms: float = 10.0):
        self.retriever, self.max_batch, self.max_wait = retriever, max_batch, max_wait_ms / 1000.0
        self.queue: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def submit(self, query: str, topk: int) -> list[dict[str, Any]]:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((query, topk, fut))
        return await fut

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            items = [await self.queue.get()]
            deadline = loop.time() + self.max_wait
            while len(items) < self.max_batch:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self.queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            queries = [q for q, _, _ in items]
            topk = max(k for _, k, _ in items)
            try:
                results = await loop.run_in_executor(None, self.retriever.search, queries, topk)
                for (_, k, fut), res in zip(items, results):
                    if not fut.done():
                        fut.set_result(res[:k])
            except Exception as e:  # noqa: BLE001
                for _, _, fut in items:
                    if not fut.done():
                        fut.set_exception(e)


def create_app(retriever: Any, default_topk: int = 3, max_batch: int = 128, max_wait_ms: float = 10.0):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from pydantic import BaseModel

    batcher = MicroBatcher(retriever, max_batch, max_wait_ms)

    class Req(BaseModel):
        queries: list[str]
        topk: int | None = None

    @asynccontextmanager
    async def lifespan(_app):
        batcher.start()
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/retrieve")
    async def retrieve(req: Req):
        k = req.topk or default_topk
        results = await asyncio.gather(*(batcher.submit(q, k) for q in req.queries))
        return {"result": results}

    return app


def build_retriever(args: argparse.Namespace) -> Any:
    if args.backend == "bm25":
        from memsearch.retrieval.retrievers import BM25Retriever

        if args.corpus_path == "toy":
            from memsearch.retrieval.toy import TOY_PASSAGES

            return BM25Retriever(passages=TOY_PASSAGES)
        return BM25Retriever(corpus_path=args.corpus_path)
    from memsearch.retrieval.retrievers import DenseRetriever

    return DenseRetriever(
        args.index_path, args.corpus_path, args.model_path, nprobe=args.nprobe, faiss_gpu=args.faiss_gpu
    )


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["dense", "bm25"], default="dense")
    ap.add_argument("--index-path")
    ap.add_argument("--corpus-path", required=True, help='jsonl corpus, or "toy" for the built-in toy corpus')
    ap.add_argument("--model-path", default="intfloat/e5-base-v2")
    ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--faiss-gpu", action="store_true")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--max-wait-ms", type=float, default=10.0)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = create_app(build_retriever(args), args.topk, args.max_batch, args.max_wait_ms)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
