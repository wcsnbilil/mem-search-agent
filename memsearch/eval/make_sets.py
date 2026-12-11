"""Build evaluation task files.

    python -m memsearch.eval.make_sets --raw data/raw --out data/eval --n-per-dataset 500 --n-scaling 320

Produces two kinds of evaluation sets:
1. Single-question benchmarks: data/eval/single/{nq,hotpotqa,2wikimultihopqa,musique,bamboogle}.jsonl
   One question per task, comparable to the setup in Search-R1 and similar papers.
2. Long-horizon scaling: data/eval/scaling/k{1,4,8,16}.jsonl
   A fixed set of questions (320 by default) drawn from the dev splits of the three
   multi-hop datasets, packed 1/4/8/16 per task. All four files contain the SAME
   questions, so difficulty is held constant and any accuracy drop as k grows is
   attributable to task length alone.
"""

from __future__ import annotations

import argparse
import os
import random

from memsearch.data.compose import compose, dedupe
from memsearch.runner import read_jsonl, write_jsonl

SINGLE = {"nq": "test", "hotpotqa": "dev", "2wikimultihopqa": "dev", "musique": "dev", "bamboogle": "test"}
SCALING_SOURCES = ["hotpotqa", "2wikimultihopqa", "musique"]
SCALING_KS = [1, 4, 8, 16]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/eval")
    ap.add_argument("--datasets", nargs="*", default=None, help="override dataset=split pairs, e.g. toy=dev")
    ap.add_argument("--scaling-sources", nargs="*", default=None)
    ap.add_argument("--n-per-dataset", type=int, default=500)
    ap.add_argument("--n-scaling", type=int, default=320, help="number of questions shared by all k (multiple of 16)")
    ap.add_argument("--ks", type=int, nargs="*", default=SCALING_KS)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    single = dict(p.split("=") for p in args.datasets) if args.datasets else SINGLE
    scaling_sources = args.scaling_sources or [s for s in SCALING_SOURCES if s in single] or list(single)
    rng = random.Random(args.seed)
    used: dict[str, set[str]] = {}

    for name, split in single.items():
        pool = dedupe(read_jsonl(os.path.join(args.raw, name, f"{split}.jsonl")))
        rng.shuffle(pool)
        picked = pool[: args.n_per_dataset]
        used[name] = {q["id"] for q in picked}
        tasks = compose(picked, len(picked), {1: 1.0}, seed=args.seed, max_reuse=1, prefix=f"eval-{name}")
        write_jsonl(os.path.join(args.out, "single", f"{name}.jsonl"), tasks)
        print(f"single/{name}: {len(tasks)} tasks")

    # scaling pool: equal share per source, disjoint from nothing in particular (it is all dev data)
    per_src = args.n_scaling // len(scaling_sources)
    pool = []
    for name in scaling_sources:
        rows = dedupe(read_jsonl(os.path.join(args.raw, name, f"{single[name]}.jsonl")))
        random.Random(args.seed + 1).shuffle(rows)
        pool += rows[:per_src]
    n = len(pool) - len(pool) % max(args.ks)
    pool = pool[:n]
    for k in args.ks:
        tasks = compose(pool, n // k, {k: 1.0}, seed=args.seed, max_reuse=1, prefix="eval-scaling")
        assert sum(len(t["questions"]) for t in tasks) == n, "every question must appear exactly once"
        write_jsonl(os.path.join(args.out, "scaling", f"k{k}.jsonl"), tasks)
        print(f"scaling/k{k}: {len(tasks)} tasks, {n} questions")


if __name__ == "__main__":
    main()
