"""Convert composed tasks into verl RL parquet (one file per context mode).

    python -m memsearch.data.build_rl --tasks data/tasks/rl_train_tasks.jsonl --split train --out-dir data/rl
    python -m memsearch.data.build_rl --tasks data/tasks/rl_val_tasks.jsonl   --split val   --out-dir data/rl

Writes data/rl/{memory,full}/{split}.parquet with the fields verl expects:
  prompt        Initial conversation (system + user).
  agent_name    Selects the agent loop for this sample (names registered in configs/agent_loops.yaml).
  data_source   Validation metrics are grouped by this field. It encodes k, so training
                logs show a separate curve for each task length.
  reward_model  Holds ground_truth. verl's data validation requires the field; the actual
                reward is computed inside the agent loop.
  extra_info    Raw task data. The agent loop reads questions, gold answers and the step budget from here.

The nested list[list[str]] of gold answers (several aliases per question) is stored as a
JSON string. Read back from parquet it would become nested numpy arrays, which are
error-prone to pass between processes; a string is the safe representation.
"""

from __future__ import annotations

import argparse
import json
import os

from memsearch import prompts
from memsearch.episode import HarnessConfig
from memsearch.runner import read_jsonl

AGENT_NAMES = {"memory": "mem_search_agent", "full": "search_agent"}


def to_row(task: dict, mode: str, split: str, index: int, cfg: HarnessConfig) -> dict:
    k = len(task["questions"])
    golds = json.dumps(task["golden_answers"], ensure_ascii=False)
    return {
        "data_source": f"memsearch_k{k}",
        "agent_name": AGENT_NAMES[mode],
        "prompt": [
            {"role": "system", "content": prompts.system_prompt(mode)},
            {"role": "user", "content": prompts.task_text(task["questions"])},
        ],
        "ability": "multi_hop_search",
        "reward_model": {"style": "rule", "ground_truth": golds},
        "extra_info": {
            "split": split,
            "index": index,
            "task_id": task["id"],
            "k": k,
            "questions": list(task["questions"]),
            "golden_answers_json": golds,
            "max_turns": cfg.turns_for(k),
            "need_tools_kwargs": False,
        },
    }


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--turns-per-question", type=int, default=3)
    ap.add_argument("--extra-turns", type=int, default=2)
    args = ap.parse_args()

    cfg = HarnessConfig(turns_per_question=args.turns_per_question, extra_turns=args.extra_turns)
    tasks = read_jsonl(args.tasks)
    for mode in ("memory", "full"):
        rows = [to_row(t, mode, args.split, i, cfg) for i, t in enumerate(tasks)]
        path = os.path.join(args.out_dir, mode, f"{args.split}.parquet")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(rows).to_parquet(path)
        print(f"{path}: {len(rows)} tasks")


if __name__ == "__main__":
    main()
