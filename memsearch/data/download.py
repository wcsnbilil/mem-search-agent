"""Download QA datasets (FlashRAG pre-processed jsonl) and the wiki-18 corpus / E5 index.

    python -m memsearch.data.download qa --out data/raw
    python -m memsearch.data.download wiki --out data/wiki          # 14GB corpus + ~60GB Flat index

If huggingface.co is unreachable, set a mirror first, e.g. `export HF_ENDPOINT=https://hf-mirror.com`.

Sources:
- QA sets come from RUC-NLPIR/FlashRAG_datasets, which normalizes every dataset to
  {id, question, golden_answers, metadata}, so one parser covers all of them.
- The corpus and index are wiki-18 (2018 Wikipedia, ~100 words per passage) and the
  matching E5 Flat index released with Search-R1, which avoids encoding 21M passages
  ourselves. To build your own index, see memsearch/retrieval/build_index.py.
"""

from __future__ import annotations

import argparse
import json
import os

QA_REPO = "RUC-NLPIR/FlashRAG_datasets"
# Dataset -> splits used. train: SFT / RL data. dev/test: evaluation.
QA_SPLITS = {
    "hotpotqa": ["train", "dev"],
    "2wikimultihopqa": ["train", "dev"],
    "musique": ["train", "dev"],
    "nq": ["test"],
    "bamboogle": ["test"],
}


def normalize_row(row: dict, source: str, split: str, idx: int) -> dict:
    meta = row.get("metadata") or {}
    keep = {k: meta[k] for k in ("type", "level", "answerable") if k in meta}
    answers = row.get("golden_answers") or []
    if isinstance(answers, str):
        answers = [answers]
    return {
        "id": f"{source}-{split}-{row.get('id', idx)}",
        "question": str(row["question"]).strip(),
        "golden_answers": [str(a) for a in answers if str(a).strip()],
        "source": source,
        "meta": keep,
    }


def download_qa(out_dir: str) -> None:
    from huggingface_hub import hf_hub_download

    for name, splits in QA_SPLITS.items():
        for split in splits:
            dst = os.path.join(out_dir, name, f"{split}.jsonl")
            if os.path.exists(dst):
                print(f"skip {dst}")
                continue
            src = hf_hub_download(QA_REPO, f"{name}/{split}.jsonl", repo_type="dataset")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            n = 0
            with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
                for i, line in enumerate(fin):
                    if not line.strip():
                        continue
                    row = normalize_row(json.loads(line), name, split, i)
                    if row["golden_answers"]:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        n += 1
            print(f"{dst}: {n} rows")


def download_wiki(out_dir: str, with_index: bool = True) -> None:
    import gzip
    import shutil

    from huggingface_hub import hf_hub_download

    os.makedirs(out_dir, exist_ok=True)
    corpus = os.path.join(out_dir, "wiki-18.jsonl")
    if not os.path.exists(corpus):
        gz = hf_hub_download("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz", repo_type="dataset", local_dir=out_dir)
        # Despite its name the file is a gzipped tar archive holding a single jsonl member. A plain
        # gunzip leaves a 512-byte tar header glued to the first passage and NUL padding at the end,
        # which shows up later as "corpus has one more passage than the index".
        with gzip.open(gz, "rb") as probe:
            is_tar = probe.read(512)[257:262] == b"ustar"
        if is_tar:
            import tarfile

            with tarfile.open(gz, "r:gz") as tar:
                member = next(m for m in tar if m.isfile())
                with tar.extractfile(member) as fin, open(corpus, "wb") as fout:
                    shutil.copyfileobj(fin, fout, length=1 << 24)
        else:
            with gzip.open(gz, "rb") as fin, open(corpus, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=1 << 24)
        os.remove(gz)
    print(f"corpus: {corpus}")
    index = os.path.join(out_dir, "e5_Flat.index")
    if with_index and not os.path.exists(index):
        parts = [
            hf_hub_download("PeterJinGo/wiki-18-e5-index", p, repo_type="dataset", local_dir=out_dir)
            for p in ("part_aa", "part_ab")
        ]
        with open(index, "wb") as fout:
            for p in parts:
                with open(p, "rb") as fin:
                    shutil.copyfileobj(fin, fout, length=1 << 24)
                os.remove(p)
    print(f"index: {index}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qa")
    q.add_argument("--out", default="data/raw")
    w = sub.add_parser("wiki")
    w.add_argument("--out", default="data/wiki")
    w.add_argument("--no-index", action="store_true")
    t = sub.add_parser("toy", help="write the built-in toy corpus and questions (CPU smoke test)")
    t.add_argument("--out", default="data/toy")
    args = ap.parse_args()
    if args.cmd == "qa":
        download_qa(args.out)
    elif args.cmd == "wiki":
        download_wiki(args.out, with_index=not args.no_index)
    else:
        from memsearch.retrieval.toy import TOY_PASSAGES, toy_pool
        from memsearch.runner import write_jsonl

        pool = toy_pool()
        write_jsonl(os.path.join(args.out, "corpus.jsonl"), TOY_PASSAGES)
        write_jsonl(os.path.join(args.out, "toy", "train.jsonl"), pool[: len(pool) * 2 // 3])
        write_jsonl(os.path.join(args.out, "toy", "dev.jsonl"), pool[len(pool) * 2 // 3 :])
        print(f"toy data written to {args.out}")


if __name__ == "__main__":
    main()
