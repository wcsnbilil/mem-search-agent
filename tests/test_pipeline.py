"""End-to-end CPU pipeline on the toy world + format compatibility with verl's datasets."""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from memsearch import prompts
from memsearch.eval.badcase import classify_question
from memsearch.runner import read_jsonl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    w = tmp_path_factory.mktemp("smoke")
    env = {**os.environ, "PYTHON": sys.executable}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "smoke_cpu.sh"), str(w)], env=env,
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return str(w)


def test_teacher_filter_keeps_only_clean_trajectories(workdir):
    kept = read_jsonl(os.path.join(workdir, "teacher", "trajs.jsonl"))
    assert kept and len({t["task"]["id"] for t in kept}) == len(kept)
    for t in kept:
        s = t["summary"]
        assert s["all_correct"] == 1.0 and s["format_error_turns"] == 0 and s["n_repeat_search"] == 0


def test_rl_pool_has_no_always_right_or_always_wrong_question(workdir):
    rows = read_jsonl(os.path.join(workdir, "pools", "rl.jsonl"))
    assert rows and all(0 < r["pass_rate"] < 1 for r in rows)


def test_scaling_sets_share_the_same_questions(workdir):
    qs = [sorted(q for t in read_jsonl(os.path.join(workdir, "eval", "scaling", f"k{k}.jsonl")) for q in t["questions"])
          for k in (1, 4, 8, 16)]
    assert qs[0] == qs[1] == qs[2] == qs[3] and len(qs[0]) == 16


def test_memory_sft_sample_matches_inference_context(workdir):
    df = pd.read_parquet(os.path.join(workdir, "sft", "memory", "train.parquet"))
    traj = {t["task"]["id"]: t for t in read_jsonl(os.path.join(workdir, "teacher", "trajs.jsonl"))}
    row = df[df["step"] == 2].iloc[0]
    msgs = row["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    t = traj[row["task_id"]]
    # the user message of step 2 is exactly what Episode.messages() showed the teacher at step 2
    expected = prompts.task_text(t["task"]["questions"]) + prompts.memory_state_block(
        t["turns"][0]["memory"], t["turns"][0]["query"], t["turns"][0]["result_text"])
    assert msgs[1]["content"] == expected
    assert msgs[2]["tool_calls"][0]["function"]["arguments"]["query"] == t["turns"][1]["query"]


def test_sft_parquet_loads_in_verl_dataset(workdir):
    pytest.importorskip("verl")
    from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

    sys.path.insert(0, os.path.dirname(__file__))
    from helpers import make_toy_tokenizer

    tok = make_toy_tokenizer()
    for mode in ("memory", "full"):
        ds = MultiTurnSFTDataset(os.path.join(workdir, "sft", mode, "train.parquet"), tok,
                                 {"max_length": 100000, "truncation": "error", "pad_mode": "no_padding"})
        item = ds[0]
        ids, mask = item["input_ids"], item["loss_mask"].bool()
        text, target = tok.decode(ids), tok.decode(ids[mask])
        assert '"name": "search"' in text.split("<|im_start|>user")[0]  # tool schema rendered into the system prompt
        assert target.startswith("<memory>\n") and ("<tool_call>\n{" in target or "<answer>\n1. " in target)
        assert "<tool_response>" not in target and "Answer" not in target.split("<memory>")[0]
        if mode == "memory":
            assert text.count("<|im_start|>assistant") == 1
        else:
            assert text.count("<|im_start|>assistant") >= 3 and "<tool_response>" in text


def test_rl_parquet_roundtrip_feeds_agent_loop(workdir):
    pytest.importorskip("verl")
    from memsearch.verl_ext.agent_loops import task_from_kwargs

    df = pd.read_parquet(os.path.join(workdir, "rl", "memory", "train.parquet"))
    row = df.iloc[0].to_dict()
    assert row["agent_name"] == "mem_search_agent" and row["data_source"].startswith("memsearch_k")
    task = task_from_kwargs({"extra_info": row["extra_info"]})
    assert task.k == row["extra_info"]["k"] and all(isinstance(g, list) for g in task.golden_answers)
    assert json.loads(row["reward_model"]["ground_truth"]) == task.golden_answers
    assert row["prompt"][1]["content"] == prompts.task_text(task.questions)


def test_badcase_categories():
    def traj(turns, answers, stop="answer"):
        return {"task": {"questions": ["q"], "golden_answers": [["Blue Moon"]]}, "stop_reason": stop,
                "final_answers": answers, "turns": turns,
                "summary": {"k": 1, "n_search": sum(t["action"] == "search" for t in turns),
                            "per_question": [{"em": 0.0, "f1": 0.0}]}}

    def turn(memory, action="search", docs=()):
        return {"memory": memory, "action": action, "query": "q", "docs": [{"title": "", "text": d} for d in docs]}

    hit = ["the answer is Blue Moon."]
    assert classify_question(traj([turn("a", docs=["nothing"]), turn("b", "answer")], ["x"]), 0) == "retrieval_miss"
    assert classify_question(traj([turn("a", docs=hit), turn("b", "answer")], ["x"]), 0) == "evidence_ignored"
    assert classify_question(traj([turn("a", docs=hit), turn("blue moon"), turn("c", "answer")], ["x"]), 0) == "memory_lost"
    assert classify_question(traj([turn("a", docs=hit), turn("Blue Moon", "answer")], ["x"]), 0) == "wrong_extraction"
    assert classify_question(traj([turn("a", "answer")], ["x"]), 0) == "no_search"
    assert classify_question(traj([turn("a", docs=hit), turn("b", "answer")], [""]), 0) == "answer_missing"
    assert classify_question(traj([turn("a", docs=hit)], [""], stop="max_turns"), 0) == "budget_exhausted"
    assert classify_question(traj([turn("a", docs=hit)], [""], stop="context_overflow"), 0) == "context_overflow"
