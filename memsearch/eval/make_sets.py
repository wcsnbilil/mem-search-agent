"""Build evaluation task files.

    python -m memsearch.eval.make_sets --raw data/raw --out data/eval --n-per-dataset 500 --n-scaling 320

产出两类评测集：
1. 标准单题评测  data/eval/single/{nq,hotpotqa,2wikimultihopqa,musique,bamboogle}.jsonl
   每个任务 1 个问题，和 Search-R1 等论文的设置可比。
2. 长程扩展评测  data/eval/scaling/k{1,4,8,16}.jsonl
   从三个多跳数据集的 dev 里固定抽同一批问题（默认 320 道），分别按每任务 1/4/8/16 题打包。
   因为四个文件里是【同一批问题】，题目难度完全相同，准确率随 k 的下降只能归因于任务变长，
   这样 "变长后掉多少" 才是干净的对比。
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
