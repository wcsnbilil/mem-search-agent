"""Estimate per-question pass rate of a model, then select questions by difficulty.

    # 1) Run the model n times on each question and record the pass rate.
    python -m memsearch.data.passrate run --pool data/raw/hotpotqa/train.jsonl --n-samples 4 \
        --temperature 1.0 --out data/passrate/base_hotpotqa.jsonl  [model and retriever flags]
    # 2) Keep questions whose pass rate falls in a range.
    python -m memsearch.data.passrate select --inp data/passrate/base_hotpotqa.jsonl \
        --min 0.0 --max 0.75 --out data/pools/hotpotqa_train_filtered.jsonl

The pipeline uses this script twice, for different reasons:
- With the BASE model, to pick SFT questions: drop questions with a high pass rate
  (--max 0.75). The model already solves them from its own knowledge or a single search,
  so teacher trajectories teach nothing new and dilute the hard questions.
- With the SFT model, to pick RL questions: keep only questions that are sometimes right
  and sometimes wrong (--min 0.01 --max 0.99, i.e. 0 < p < 1). GRPO advantages are
  relative within a group; when all n rollouts are right or all are wrong, every
  advantage is zero and the question costs compute without producing a gradient.

A pass is strict EM; F1 is recorded only for reference. Temperature must be > 0, or all n
samples are identical and the pass rate can only be 0 or 1.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict

from memsearch.cli import add_harness_args, harness_config
from memsearch.episode import Task
from memsearch.llm import add_llm_args, build_llm
from memsearch.retrieval.client import build_retriever_client
from memsearch.runner import read_jsonl, run_many, write_jsonl


def aggregate(pool: list[dict], trajs: list[dict]) -> list[dict]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for t in trajs:
        by_id[t["task"]["id"]].append(t["summary"])
    out = []
    for q in pool:
        ss = by_id.get(q["id"])
        if not ss:
            continue
        n = len(ss)
        out.append(
            {
                **q,
                "pass_rate": sum(s["em"] for s in ss) / n,
                "mean_f1": sum(s["f1"] for s in ss) / n,
                "mean_search": sum(s["n_search"] for s in ss) / n,
                "format_error_rate": sum(s["format_error_rate"] for s in ss) / n,
                "n_samples": n,
            }
        )
    return out


async def run(args: argparse.Namespace) -> None:
    pool = read_jsonl(args.pool)
    if args.limit:
        pool = pool[: args.limit]
    tasks = [Task(id=q["id"], questions=[q["question"]], golden_answers=[q["golden_answers"]],
                  sources=[q.get("source", "")]) for q in pool]
    llm, retriever = build_llm(args), build_retriever_client(args.retriever_url)
    trajs = await run_many(tasks, llm, retriever, harness_config(args), args.out + ".trajs.jsonl",
                           n_samples=args.n_samples, concurrency=args.concurrency, desc="pass-rate")
    await llm.aclose()
    await retriever.aclose()
    rows = aggregate(pool, trajs)
    write_jsonl(args.out, rows)
    hist = defaultdict(int)
    for r in rows:
        hist[round(r["pass_rate"], 2)] += 1
    print(f"{len(rows)} questions -> {args.out}")
    print("pass-rate histogram:", dict(sorted(hist.items())))


def select(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.inp)
    keep = [r for r in rows if args.min <= r["pass_rate"] <= args.max]
    write_jsonl(args.out, keep)
    print(f"kept {len(keep)}/{len(rows)} questions with pass_rate in [{args.min}, {args.max}] -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pool", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n-samples", type=int, default=4)
    add_harness_args(r)
    add_llm_args(r)
    r.set_defaults(temperature=1.0)
    s = sub.add_parser("select")
    s.add_argument("--inp", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--min", type=float, default=0.0)
    s.add_argument("--max", type=float, default=0.75)
    args = ap.parse_args()
    if args.cmd == "run":
        asyncio.run(run(args))
    else:
        select(args)


if __name__ == "__main__":
    main()
