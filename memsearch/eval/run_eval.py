"""Evaluate one model in one context mode on a set of task files.

    python -m memsearch.eval.run_eval --run-name grpo_memory --mode memory \
        --tasks data/eval/single/*.jsonl data/eval/scaling/*.jsonl \
        --base-url http://127.0.0.1:8001/v1 --model <served-name> --tokenizer <hf-path> \
        --retriever-url http://127.0.0.1:8000 --out-dir outputs/eval

For each task file this writes:
  outputs/eval/<run-name>/<set>/<file>.trajs.jsonl    Full trajectories (input to bad-case analysis; resumable).
  outputs/eval/<run-name>/<set>/<file>.metrics.json   Aggregated metrics.
Evaluation defaults to temperature=0 (greedy) for reproducibility.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict
from typing import Any

from memsearch.cli import add_harness_args, harness_config
from memsearch.llm import add_llm_args, build_llm
from memsearch.retrieval.client import build_retriever_client
from memsearch.runner import load_tasks, run_many

MEAN_KEYS = ["em", "f1", "cem", "all_correct", "answered", "n_turns", "n_search", "peak_context_tokens",
             "total_prompt_tokens", "format_error_rate", "repeat_search_rate"]


def aggregate(trajs: list[dict[str, Any]]) -> dict[str, Any]:
    """Averages per-trajectory summaries into file-level metrics, with a per-dataset breakdown."""
    n = len(trajs)
    if n == 0:
        return {"n_tasks": 0}
    out: dict[str, Any] = {"n_tasks": n, "n_questions": sum(t["summary"]["k"] for t in trajs)}
    for key in MEAN_KEYS:
        out[key] = sum(t["summary"][key] for t in trajs) / n
    out["max_peak_context_tokens"] = max(t["summary"]["peak_context_tokens"] for t in trajs)
    out["stop_reasons"] = dict(Counter(t["summary"]["stop_reason"] for t in trajs))
    # question-level breakdown by source dataset
    by_src: dict[str, list[dict[str, float]]] = defaultdict(list)
    for t in trajs:
        sources = t["task"].get("sources") or ["unknown"] * t["summary"]["k"]
        for src, s in zip(sources, t["summary"]["per_question"]):
            by_src[src].append(s)
    out["by_source"] = {
        src: {"n": len(v), "em": sum(s["em"] for s in v) / len(v), "f1": sum(s["f1"] for s in v) / len(v)}
        for src, v in sorted(by_src.items())
    }
    return out


async def main_async(args: argparse.Namespace) -> None:
    """Evaluates every task file and prints a summary table."""
    llm, retriever = build_llm(args), build_retriever_client(args.retriever_url)
    cfg = harness_config(args)
    rows = []
    natural = lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)]  # noqa: E731  k4 before k16
    for path in sorted(args.tasks, key=natural):
        set_name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        stem = os.path.splitext(os.path.basename(path))[0]
        out_base = os.path.join(args.out_dir, args.run_name, set_name, stem)
        tasks = load_tasks(path, args.limit or None)
        trajs = await run_many(tasks, llm, retriever, cfg, out_base + ".trajs.jsonl",
                               concurrency=args.concurrency, desc=f"{set_name}/{stem}")
        ids = {t.id for t in tasks}
        metrics = aggregate([t for t in trajs if t["task"]["id"] in ids])
        metrics.update({"run_name": args.run_name, "mode": args.mode, "set": set_name, "file": stem})
        with open(out_base + ".metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        rows.append(metrics)
    await llm.aclose()
    await retriever.aclose()

    print(f"\n== {args.run_name} ({args.mode}) ==")
    print(f"{'set/file':32s} {'EM':>6s} {'F1':>6s} {'turns':>6s} {'search':>6s} {'peak_ctx':>9s} {'fmt_err':>8s} {'repeat':>7s}")
    for m in rows:
        print(f"{m['set'] + '/' + m['file']:32s} {m['em']:6.3f} {m['f1']:6.3f} {m['n_turns']:6.2f} "
              f"{m['n_search']:6.2f} {m['peak_context_tokens']:9.0f} {m['format_error_rate']:8.3f} "
              f"{m['repeat_search_rate']:7.3f}")


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", default="outputs/eval")
    add_harness_args(ap)
    add_llm_args(ap)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
