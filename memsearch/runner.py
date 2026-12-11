"""Run episodes concurrently against an LLM backend + retriever, writing one JSON line per trajectory.

Runs are resumable: any (task_id, sample_idx) already present in the output file is
skipped, so an interrupted job picks up where it left off.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Iterable

from tqdm import tqdm

from memsearch.episode import Episode, HarnessConfig, Task, summarize
from memsearch.llm import ContextOverflow


async def run_episode(task: Task, llm: Any, retriever: Any, cfg: HarnessConfig) -> dict[str, Any]:
    """Runs one episode to completion.

    Returns:
        The trajectory dict from Episode.to_dict(), with a "summary" entry added.
    """
    ep = Episode(task, cfg)
    while not ep.done:
        try:
            out = await llm.generate(ep.messages())
        except ContextOverflow:
            ep.mark_overflow()
            break
        if cfg.max_context_tokens and (out.prompt_tokens or 0) > cfg.max_context_tokens:
            ep.mark_overflow()
            break
        ep.observe(out.text, out.prompt_tokens, out.completion_tokens)
        if ep.pending_query is not None:
            docs = (await retriever.search([ep.pending_query], cfg.topk))[0]
            ep.add_search_result(docs)
    traj = ep.to_dict()
    traj["summary"] = summarize(traj)
    return traj


def read_jsonl(path: str) -> list[dict[str, Any]]:
    """Reads a JSONL file into a list of dicts, skipping blank lines."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict[str, Any]]) -> None:
    """Writes rows to a JSONL file, creating parent directories as needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def run_many(
    tasks: list[Task],
    llm: Any,
    retriever: Any,
    cfg: HarnessConfig,
    out_path: str,
    n_samples: int = 1,
    concurrency: int = 32,
    desc: str = "episodes",
) -> list[dict[str, Any]]:
    """Run every task n_samples times. Returns all trajectories (including ones resumed from out_path)."""
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if os.path.exists(out_path):
        for row in read_jsonl(out_path):
            done[(row["task"]["id"], row.get("sample_idx", 0))] = row
    todo = [(t, s) for t in tasks for s in range(n_samples) if (t.id, s) not in done]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    bar = tqdm(total=len(todo), desc=desc)
    results = list(done.values())

    with open(out_path, "a", encoding="utf-8") as f:

        async def worker(task: Task, s: int) -> None:
            async with sem:
                traj = await run_episode(task, llm, retriever, cfg)
            traj["sample_idx"] = s
            async with lock:
                f.write(json.dumps(traj, ensure_ascii=False) + "\n")
                f.flush()
                results.append(traj)
                bar.update(1)

        await asyncio.gather(*(worker(t, s) for t, s in todo))
    bar.close()
    return results


def load_tasks(path: str, limit: int | None = None) -> list[Task]:
    """Loads tasks from a JSONL file, optionally keeping only the first `limit`."""
    rows = read_jsonl(path)
    if limit:
        rows = rows[:limit]
    return [Task.from_dict(r) for r in rows]
