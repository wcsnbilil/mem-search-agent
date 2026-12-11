"""Turn accepted teacher trajectories into SFT parquet files for verl's sft_trainer.

    python -m memsearch.data.build_sft --trajs data/teacher/trajs.jsonl --out-dir data/sft --val-ratio 0.02

One set of trajectories yields two datasets. Both ablation arms share the same teacher
behavior and differ only in how context is presented:
  data/sft/memory/{train,val}.parquet   One sample per step:
                                        [system, user(task + previous memory + previous results)] -> assistant
  data/sft/full/{train,val}.parquet     One sample per trajectory: a standard multi-turn
                                        tool-calling conversation, with loss on every assistant turn.

Why memory mode is split into per-step samples: the context at step t during training
must match inference exactly. Old history is already gone at inference time, so it must
not appear in training samples either.

Assistant messages are stored as content + structured tool_calls, which Qwen's chat template renders as
    <memory>...</memory>\\n<tool_call>\\n{"name": "search", "arguments": {...}}\\n</tool_call>
the same surface form the model generates and the harness parses during RL rollouts.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Any

from memsearch import prompts
from memsearch.runner import read_jsonl


def _msg(role: str, content: str, tool_calls: list | None = None) -> dict[str, Any]:
    # every message carries the same keys so that parquet gets one stable schema
    return {"role": role, "content": content, "tool_calls": tool_calls}


def _assistant(turn: dict[str, Any], final_answers: list[str]) -> dict[str, Any]:
    m = prompts.assistant_message(turn["memory"], turn["action"], turn["query"], final_answers)
    return _msg("assistant", m["content"], m.get("tool_calls"))


def memory_samples(traj: dict[str, Any]) -> list[dict[str, Any]]:
    task = prompts.task_text(traj["task"]["questions"])
    system = _msg("system", prompts.system_prompt("memory"))
    rows, prev = [], None
    for turn in traj["turns"]:
        user = task
        if prev is not None:
            user += prompts.memory_state_block(prev["memory"], prev["query"] or "", prev["result_text"])
        rows.append(
            {
                "messages": [system, _msg("user", user), _assistant(turn, traj["final_answers"])],
                "tools": prompts.TOOLS,
                "enable_thinking": False,
                "task_id": traj["task"]["id"],
                "step": turn["step"],
            }
        )
        prev = turn
    return rows


def full_sample(traj: dict[str, Any]) -> dict[str, Any]:
    msgs = [_msg("system", prompts.system_prompt("full")), _msg("user", prompts.task_text(traj["task"]["questions"]))]
    for turn in traj["turns"]:
        msgs.append(_assistant(turn, traj["final_answers"]))
        if turn["action"] == "search":
            msgs.append(_msg("tool", turn["result_text"]))
    return {"messages": msgs, "tools": prompts.TOOLS, "enable_thinking": False, "task_id": traj["task"]["id"],
            "step": len(traj["turns"])}


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--trajs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    trajs = [t for p in args.trajs for t in read_jsonl(p)]
    random.Random(args.seed).shuffle(trajs)
    n_val = max(1, int(len(trajs) * args.val_ratio)) if len(trajs) > 1 else 0
    splits = {"val": trajs[:n_val], "train": trajs[n_val:]}  # split by trajectory, never by step

    for mode in ("memory", "full"):
        os.makedirs(os.path.join(args.out_dir, mode), exist_ok=True)
        for split, items in splits.items():
            rows = [r for t in items for r in memory_samples(t)] if mode == "memory" else [full_sample(t) for t in items]
            path = os.path.join(args.out_dir, mode, f"{split}.parquet")
            pd.DataFrame(rows).to_parquet(path)
            print(f"{path}: {len(rows)} samples from {len(items)} trajectories")


if __name__ == "__main__":
    main()
