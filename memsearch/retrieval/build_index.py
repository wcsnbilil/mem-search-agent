"""Build or convert a FAISS index.

1) 从语料从头编码（自己的语料，或想体验一遍建库流程时用；wiki-18 全量在一张 4090 上约 3~4 小时）：
    python -m memsearch.retrieval.build_index encode --corpus-path wiki-18.jsonl --out e5_ivf.index \
        --factory "IVF16384,SQ8"

2) 把 Search-R1 作者放出来的现成 Flat 索引转成省内存的 IVF-SQ8（不用重新编码，纯 CPU）：
    python -m memsearch.retrieval.build_index convert --src e5_Flat.index --out e5_ivf_sq8.index

为什么要转：Flat 索引 = 2100 万 x 768 维 float32 ≈ 64GB，检索是暴力内积，必须放 GPU 才够快。
IVF16384,SQ8 把向量量化成 1 字节/维（约 16GB），只扫最近的 nprobe 个桶，CPU 上就能毫秒级检索，
代价是召回率略降（nprobe=64 时一般损失 1~2 个点）。租卡时内存和显存都是钱，这是一个典型的工程取舍。
"""

from __future__ import annotations

import argparse

import numpy as np
from tqdm import tqdm


def _new_index(factory: str, dim: int):
    import faiss

    return faiss.index_factory(dim, factory, faiss.METRIC_INNER_PRODUCT)


def encode(args: argparse.Namespace) -> None:
    import faiss

    from memsearch.retrieval.corpus import iter_corpus
    from memsearch.retrieval.retrievers import E5Encoder

    enc = E5Encoder(args.model_path)
    texts = [f'{p["title"]}\n{p["text"]}' if p["title"] else p["text"] for p in tqdm(iter_corpus(args.corpus_path))]
    print(f"{len(texts)} passages")

    index = None
    train_n = min(len(texts), args.train_size)
    first = enc.encode(texts[:train_n], is_query=False, batch_size=args.batch_size)
    index = _new_index(args.factory, first.shape[1])
    if not index.is_trained:
        index.train(first)
    index.add(first)
    for i in tqdm(range(train_n, len(texts), args.chunk), desc="encode+add"):
        index.add(enc.encode(texts[i : i + args.chunk], is_query=False, batch_size=args.batch_size))
    faiss.write_index(index, args.out)
    print(f"wrote {args.out} ntotal={index.ntotal}")


def convert(args: argparse.Namespace) -> None:
    import faiss

    src = faiss.read_index(args.src, faiss.IO_FLAG_MMAP)
    n, dim = src.ntotal, src.d
    print(f"source index: ntotal={n} dim={dim}")
    rng = np.random.default_rng(0)
    train_n = min(n, args.train_size)
    # contiguous blocks at random offsets: cheap to reconstruct from an mmapped flat index
    block = 10000
    starts = rng.choice(max(n - block, 1), size=max(train_n // block, 1), replace=False)
    train = np.concatenate([src.reconstruct_n(int(s), min(block, n - int(s))) for s in tqdm(starts, desc="sample")])
    dst = _new_index(args.factory, dim)
    dst.train(train)
    for i in tqdm(range(0, n, args.chunk), desc="add"):
        dst.add(src.reconstruct_n(i, min(args.chunk, n - i)))
    faiss.write_index(dst, args.out)
    print(f"wrote {args.out} ntotal={dst.ntotal}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--corpus-path", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--model-path", default="intfloat/e5-base-v2")
    e.add_argument("--factory", default="IVF16384,SQ8", help='FAISS factory string; "Flat" for exact search')
    e.add_argument("--train-size", type=int, default=1_000_000)
    e.add_argument("--chunk", type=int, default=200_000)
    e.add_argument("--batch-size", type=int, default=512)
    e.set_defaults(fn=encode)
    c = sub.add_parser("convert")
    c.add_argument("--src", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--factory", default="IVF16384,SQ8")
    c.add_argument("--train-size", type=int, default=1_000_000)
    c.add_argument("--chunk", type=int, default=200_000)
    c.set_defaults(fn=convert)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
