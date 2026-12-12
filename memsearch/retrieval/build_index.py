"""Build or convert a FAISS index.

1) Encode a corpus from scratch. Use this for your own corpus; all of wiki-18 takes a few
   hours on a single consumer GPU:
    python -m memsearch.retrieval.build_index encode --corpus-path wiki-18.jsonl --out e5_ivf.index \
        --factory "IVF16384,SQ8"

2) Convert the prebuilt Flat index released with Search-R1 into IVF-SQ8. No re-encoding, CPU only:
    python -m memsearch.retrieval.build_index convert --src e5_Flat.index --out e5_ivf_sq8.index

Why convert: the Flat index is 21M x 768 float32, about 64GB, and exact inner-product
search over it is only fast enough on GPU. IVF16384,SQ8 quantizes vectors to one byte per
dimension (about 16GB) and scans only the nearest `nprobe` lists, giving millisecond
search on CPU at a small recall cost. This frees the GPU for training.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
from tqdm import tqdm


def _new_index(factory: str, dim: int):
    import faiss

    return faiss.index_factory(dim, factory, faiss.METRIC_INNER_PRODUCT)


def encode(args: argparse.Namespace) -> None:
    """Encodes a corpus with E5 and writes a FAISS index."""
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
    """Converts an existing FAISS index to another index type without re-encoding."""
    import faiss

    src = _FlatVectors(args.src)
    n, dim = src.ntotal, src.d
    print(f"source index: ntotal={n} dim={dim}")
    rng = np.random.default_rng(0)
    train_n = min(n, args.train_size)
    # contiguous blocks at random offsets: cheap to read from the flat file
    block = 10000
    starts = rng.choice(max(n - block, 1), size=max(train_n // block, 1), replace=False)
    train = np.concatenate([src.read(int(s), min(block, n - int(s))) for s in tqdm(starts, desc="sample")])
    m = re.fullmatch(r"IVF(\d+),SQ8", args.factory)
    device = getattr(args, "device", "auto")
    use_gpu = device == "cuda" or (device == "auto" and m is not None and _cuda_available())
    if use_gpu:
        if m is None:
            raise ValueError("--device cuda only supports IVF<nlist>,SQ8 factories")
        dst = _convert_ivf_sq8_gpu(src, train, int(m.group(1)), args.chunk, getattr(args, "kmeans_iters", 10))
    else:
        dst = _new_index(args.factory, dim)
        dst.train(train)
        del train
        for i in tqdm(range(0, n, args.chunk), desc="add"):
            dst.add(src.read(i, min(args.chunk, n - i)))
    faiss.write_index(dst, args.out)
    print(f"wrote {args.out} ntotal={dst.ntotal}")


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _convert_ivf_sq8_gpu(src: "_FlatVectors", train: np.ndarray, nlist: int, chunk: int, iters: int):
    """IVF-SQ8 conversion with the coarse quantizer work done on GPU.

    On CPU the k-means training and the list assignment of 21M vectors against 16384
    centroids take hours. Here torch runs both on GPU (a few minutes, about 2GB of GPU
    memory) and faiss only stores the codes. Centroids are kept unit-norm (spherical
    k-means), which suits the L2-normalized E5 embeddings searched by inner product.
    Vectors are stored without residual encoding so that no CPU-side assignment is needed.
    """
    import faiss
    import torch

    dev = torch.device("cuda")
    x = torch.from_numpy(train).to(dev)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:nlist]
    cent = torch.nn.functional.normalize(x[perm.to(dev)].clone(), dim=1)

    def assign(v: "torch.Tensor") -> "torch.Tensor":
        return torch.cat([(v[i : i + 16384] @ cent.T).argmax(1) for i in range(0, len(v), 16384)])

    for _ in tqdm(range(iters), desc="kmeans"):
        a = assign(x)
        sums = torch.zeros_like(cent).index_add_(0, a, x)
        empty = torch.bincount(a, minlength=nlist) == 0
        sums[empty] = cent[empty]  # an empty cluster keeps its previous centroid
        cent = torch.nn.functional.normalize(sums, dim=1)
    sizes = torch.bincount(assign(x), minlength=nlist)
    print(f"kmeans done: {int((sizes == 0).sum())} empty lists, largest holds {int(sizes.max())} of {len(x)} samples")

    quantizer = faiss.IndexFlatIP(src.d)
    quantizer.add(cent.cpu().numpy())
    dst = faiss.IndexIVFScalarQuantizer(
        quantizer, src.d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT, False
    )
    dst.train(train[:200_000])  # the quantizer is already populated, so this only fits the SQ8 ranges
    del x, train
    n = src.ntotal
    for i in tqdm(range(0, n, chunk), desc="add"):
        vecs = np.ascontiguousarray(src.read(i, min(chunk, n - i)))
        lists = assign(torch.from_numpy(vecs).to(dev)).cpu().numpy().astype(np.int64)
        ids = np.arange(i, i + len(vecs), dtype=np.int64)
        dst.add_core(len(vecs), faiss.swig_ptr(vecs), faiss.swig_ptr(ids), faiss.swig_ptr(lists))
    return dst


class _FlatVectors:
    """Reads vectors straight out of a FAISS IndexFlat file, one chunk at a time.

    faiss.read_index(..., IO_FLAG_MMAP) still pulls the whole 64GB index into memory for a
    flat index, which does not fit next to anything else. An IndexFlat file is a short
    header followed by ntotal * d float32 values, so plain file reads are enough. The page
    cache of each chunk is dropped after reading to keep memory use flat.
    """

    def __init__(self, path: str) -> None:
        import os
        import struct

        self.path = path
        with open(path, "rb") as f:
            head = f.read(24)
        fourcc, self.d, self.ntotal = head[:4], *struct.unpack("<iq", head[4:16])
        if fourcc not in (b"IxFI", b"IxF2", b"IxFl"):
            raise ValueError(f"{path} is not a FAISS flat index (fourcc={fourcc!r}); use `encode` instead")
        self.offset = os.path.getsize(path) - self.ntotal * self.d * 4
        if not 0 < self.offset < 256:
            raise ValueError(f"unexpected flat index layout in {path} (header of {self.offset} bytes)")
        self._fd = os.open(path, os.O_RDONLY)

    def read(self, start: int, count: int) -> np.ndarray:
        import os

        nbytes, pos = count * self.d * 4, self.offset + start * self.d * 4
        buf = bytearray(nbytes)
        view, done = memoryview(buf), 0
        while done < nbytes:
            got = os.preadv(self._fd, [view[done:]], pos + done)
            if got <= 0:
                raise OSError(f"short read from {self.path}")
            done += got
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self._fd, pos, nbytes, os.POSIX_FADV_DONTNEED)
        return np.frombuffer(buf, dtype=np.float32).reshape(count, self.d)


def main() -> None:
    """CLI entry point."""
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
    c.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="cuda runs k-means and list assignment on GPU (IVF<nlist>,SQ8 only); cpu uses faiss alone")
    c.add_argument("--kmeans-iters", type=int, default=10)
    c.set_defaults(fn=convert)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
