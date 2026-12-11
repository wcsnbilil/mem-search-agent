"""Generate SFT trajectories with a teacher model inside the real retrieval environment.

    python -m memsearch.data.gen_teacher --tasks data/tasks/sft_tasks.jsonl --out data/teacher/trajs.jsonl \
        --backend chat --base-url https://.../v1 --model <teacher> --temperature 0.7 [--retriever-url ...]

The teacher runs in memory mode: at each step it sees only its own memory and the latest
search result. The memory it writes is therefore, by construction, sufficient to continue
from on its own, which is exactly what the student should imitate.

A trajectory is kept only if it satisfies all of the following (rejection sampling):
  1. Every question is an exact match.       The student must not imitate wrong answers.
  2. Every step is well-formed.               Teaching the format is the first goal of SFT.
  3. No repeated search.                      Bad habits should not be distilled.
  4. At least one search.                     Answers from the teacher's own knowledge teach no search behavior.
  5. Memory stays under a length cap.         Copying results verbatim into memory is not compression.
Rejection reasons are counted and printed, which doubles as a bad-case report for the teacher.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter

from memsearch.cli import add_harness_args, harness_config
from memsearch.llm import add_llm_args, build_llm
from memsearch.retrieval.client import build_retriever_client
from memsearch.runner import load_tasks, run_many, write_jsonl


def reject_reason(traj: dict, max_memory_chars: int = 1500, min_search: int = 1) -> str | None:
    s = traj["summary"]
    if s["stop_reason"] != "answer":
        return f"stop_{s['stop_reason']}"
    if s["format_error_turns"] > 0:
        return "format_error"
    if s["all_correct"] < 1.0:
        return "wrong_answer"
    if s["n_repeat_search"] > 0:
        return "repeat_search"
    if s["n_search"] < min_search:
        return "no_search"
    if any(len(t["memory"]) > max_memory_chars for t in traj["turns"]):
        return "memory_too_long"
    return None


async def main_async(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.tasks, args.limit or None)
    llm, retriever = build_llm(args), build_retriever_client(args.retriever_url)
    trajs = await run_many(tasks, llm, retriever, harness_config(args), args.out + ".all.jsonl",
                           n_samples=args.n_samples, concurrency=args.concurrency, desc="teacher")
    await llm.aclose()
    await retriever.aclose()

    reasons, kept, seen = Counter(), [], set()
    for t in trajs:
        r = reject_reason(t, args.max_memory_chars, args.min_search)
        reasons[r or "kept"] += 1
        # Keep one trajectory per task even when it is sampled several times, so easy tasks do not dominate the SFT data.
        if r is None and t["task"]["id"] not in seen:
            seen.add(t["task"]["id"])
            kept.append(t)
    write_jsonl(args.out, kept)
    print(f"kept {len(kept)} trajectories for {len(tasks)} tasks -> {args.out}")
    print("outcome counts:", dict(reasons))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=1, help="attempts per task; the first accepted one is kept")
    ap.add_argument("--max-memory-chars", type=int, default=1500)
    ap.add_argument("--min-search", type=int, default=1)
    add_harness_args(ap, default_mode="memory")
    add_llm_args(ap)
    ap.set_defaults(backend="chat", temperature=0.7, max_tokens=768)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
