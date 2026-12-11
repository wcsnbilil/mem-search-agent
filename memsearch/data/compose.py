"""Compose single questions into multi-objective long tasks (MEM1-style).

    python -m memsearch.data.compose --pools data/raw/hotpotqa/train.jsonl data/raw/musique/train.jsonl \
        --k-dist 1:0.2,2:0.4,3:0.2,4:0.2 --n 20000 --out data/tasks/train_tasks.jsonl

Why compose: a single multi-hop question needs only 2-4 searches, so the context never
overflows and a memory mechanism has nothing to do. Packing k unrelated questions into
one task makes trajectory length grow linearly with k and forces the model to still
remember earlier answers while working on later questions. Training uses small k (1-4);
evaluation extrapolates to 8 and 16.

Conventions:
- Questions from all input pools are mixed within a task, so the model cannot specialize
  on one dataset's style.
- Each question is reused at most --max-reuse times, so no small set gets memorized.
- --prefix namespaces task ids so training and evaluation tasks never collide.
"""

from __future__ import annotations

import argparse
import random
from typing import Any

from memsearch.runner import read_jsonl, write_jsonl


def parse_k_dist(spec: str) -> dict[int, float]:
    dist = {}
    for part in spec.split(","):
        k, _, w = part.partition(":")
        dist[int(k)] = float(w) if w else 1.0
    total = sum(dist.values())
    return {k: w / total for k, w in dist.items()}


def dedupe(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for q in pool:
        key = " ".join(q["question"].lower().split())
        if key not in seen and q.get("golden_answers"):
            seen.add(key)
            out.append(q)
    return out


def compose(
    pool: list[dict[str, Any]],
    n_tasks: int,
    k_dist: dict[int, float],
    seed: int = 0,
    max_reuse: int = 2,
    prefix: str = "task",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = dedupe(pool)
    ks, ws = list(k_dist), list(k_dist.values())
    # a bag where each question appears max_reuse times; shuffled once, consumed sequentially
    bag = [i for i in range(len(pool)) for _ in range(max_reuse)]
    rng.shuffle(bag)
    tasks, ptr = [], 0
    while len(tasks) < n_tasks:
        k = rng.choices(ks, ws)[0]
        chosen: list[int] = []
        scanned = 0
        while len(chosen) < k and ptr + scanned < len(bag):
            cand = bag[ptr + scanned]
            scanned += 1
            if cand not in chosen:  # no duplicate question inside one task
                chosen.append(cand)
        ptr += scanned
        if len(chosen) < k:
            break  # pool exhausted
        qs = [pool[i] for i in chosen]
        tasks.append(
            {
                "id": f"{prefix}-k{k}-{len(tasks)}",
                "questions": [q["question"] for q in qs],
                "golden_answers": [q["golden_answers"] for q in qs],
                "sources": [q.get("source", "") for q in qs],
                "meta": {"k": k, "question_ids": [q["id"] for q in qs]},
            }
        )
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True, help="jsonl files in the unified question schema")
    ap.add_argument("--per-pool", type=int, default=0, help="sample at most this many questions per pool (0 = all)")
    ap.add_argument("--k-dist", default="1:0.2,2:0.4,3:0.2,4:0.2", help='e.g. "4" or "1:0.2,2:0.8"')
    ap.add_argument("--n", type=int, required=True, help="number of tasks")
    ap.add_argument("--max-reuse", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="task")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pool: list[dict[str, Any]] = []
    for p in args.pools:
        rows = read_jsonl(p)
        if args.per_pool and len(rows) > args.per_pool:
            rows = rng.sample(rows, args.per_pool)
        pool += rows
    tasks = compose(pool, args.n, parse_k_dist(args.k_dist), args.seed, args.max_reuse, args.prefix)
    write_jsonl(args.out, tasks)
    from collections import Counter

    print(f"{len(tasks)} tasks -> {args.out}; k distribution: {dict(Counter(t['meta']['k'] for t in tasks))}")
    if len(tasks) < args.n:
        print(f"WARNING: pool exhausted, asked for {args.n}")


if __name__ == "__main__":
    main()
