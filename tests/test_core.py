import asyncio
import json

from memsearch import prompts
from memsearch.episode import Episode, HarnessConfig, Task
from memsearch.llm import ScriptedLLM, flatten_tool_messages
from memsearch.parsing import parse_step
from memsearch.retrieval.client import build_retriever_client
from memsearch.retrieval.toy import TOY_QUESTIONS, ToyPolicy
from memsearch.reward import RewardConfig, compute_reward
from memsearch.runner import run_episode
from memsearch.scoring import exact_match, f1_score, normalize_answer, parse_answers


def toy_task(k=2, start=0):
    qs = TOY_QUESTIONS[start : start + k]
    return Task(id=f"t{start}-{k}", questions=[q["question"] for q in qs],
                golden_answers=[q["golden_answers"] for q in qs])


def test_scoring():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("the Paris", ["Paris"]) == 1.0
    assert exact_match("", [""]) == 0.0
    assert 0 < f1_score("Barack Obama Jr", ["Barack Obama"]) < 1
    assert f1_score("no", ["yes"]) == 0.0
    assert parse_answers("1. Paris\n2) 1998\n", 3) == ["Paris", "1998", ""]
    assert parse_answers("Paris", 1) == ["Paris"]
    assert parse_answers("3. x\n1. a", 2) == ["a", ""]


def test_parse_step():
    ok = parse_step(prompts.canonical_assistant_text("found A", "search", "who is A", None))
    assert ok.format_ok and ok.action == "search" and ok.query == "who is A" and ok.memory == "found A"
    ans = parse_step(prompts.canonical_assistant_text("done", "answer", None, ["x", "y"]) + "<|im_end|>")
    assert ans.format_ok and ans.action == "answer" and parse_answers(ans.answer_block, 2) == ["x", "y"]
    assert "no_memory" in parse_step('<tool_call>\n{"name": "search", "arguments": {"query": "q"}}\n</tool_call>').errors
    bad = parse_step('<memory>m</memory><tool_call>{"name": "search", "arguments": {query: 1}}</tool_call>')
    assert bad.action == "none" and "bad_tool_json" in bad.errors and "no_action" in bad.errors
    assert "unknown_tool" in parse_step('<memory>m</memory><tool_call>{"name": "x", "arguments": {}}</tool_call>').errors
    assert "truncated" in parse_step("<memory>m</memory><answer>1. a").errors
    two = parse_step('<memory>m</memory><tool_call>{"name": "search", "arguments": {"query": "q"}}</tool_call>'
                     "<answer>1. a</answer>")
    assert two.action == "search" and "multi_action" in two.errors
    think = parse_step("<think>hmm <answer>no</answer></think><memory>m</memory><answer>1. a</answer>")
    assert think.format_ok and think.answer_block == "1. a"


def test_context_modes_differ_only_in_history():
    task = toy_task(2)
    docs = [{"id": "1", "title": "T", "text": "some text"}]
    eps = {m: Episode(task, HarnessConfig(mode=m)) for m in ("full", "memory")}
    for ep in eps.values():
        for i in range(3):
            ep.observe(prompts.canonical_assistant_text(f"note {i}", "search", f"q{i}", None))
            ep.add_search_result(docs)
    full, mem = eps["full"].messages(), eps["memory"].messages()
    assert len(full) == 2 + 3 * 2 and len(mem) == 2
    # memory mode keeps only the latest memory and result
    assert "note 2" in mem[1]["content"] and "note 1" not in mem[1]["content"] and "q2" in mem[1]["content"]
    # full mode keeps everything, as structured tool calls
    assert full[2]["tool_calls"][0]["function"]["arguments"] == {"query": "q0"}
    assert full[2]["content"] == "<memory>\nnote 0\n</memory>"
    assert full[3]["role"] == "tool" and "[Step 1/8 used.]" in full[3]["content"]
    flat = flatten_tool_messages(full)
    assert flat[2]["content"] == prompts.canonical_assistant_text("note 0", "search", "q0", None)
    assert flat[3]["role"] == "user" and flat[3]["content"].startswith("<tool_response>")


def test_budget_and_stop_reasons():
    task = toy_task(1)
    ep = Episode(task, HarnessConfig(mode="memory", max_turns=2))
    ep.observe(prompts.canonical_assistant_text("m", "search", "q", None))
    text = ep.add_search_result([])
    assert "FINAL step" in text and "No results found." in text
    ep.observe(prompts.canonical_assistant_text("m", "search", "q2", None))
    assert ep.done and ep.stop_reason == "max_turns" and ep.final_answers() == [""]
    ep2 = Episode(task, HarnessConfig(mode="full"))
    ep2.observe("I do not know the format")
    assert ep2.stop_reason == "no_action"


def run(policy, task, mode):
    cfg = HarnessConfig(mode=mode)
    return asyncio.run(run_episode(task, ScriptedLLM(policy), build_retriever_client("toy"), cfg))


def test_oracle_solves_toy_tasks_in_both_modes():
    for mode in ("full", "memory"):
        traj = run(ToyPolicy(), toy_task(3, start=4), mode)
        s = traj["summary"]
        assert s["all_correct"] == 1.0 and s["format_error_rate"] == 0.0 and s["n_search"] == 6, (mode, s)
        reward, info = compute_reward(s)
        assert reward == 1.0 and info["em"] == 1.0
        # the toy BM25 retriever really returns the supporting passage
        assert any(TOY_QUESTIONS[4]["golden_answers"][0] in d["text"] for t in traj["turns"] for d in t["docs"])
        json.dumps(traj)


def test_memory_mode_context_stays_flat():
    full = run(ToyPolicy(), toy_task(8), "full")["summary"]
    mem = run(ToyPolicy(), toy_task(8), "memory")["summary"]
    assert full["all_correct"] == mem["all_correct"] == 1.0
    assert mem["peak_context_tokens"] < full["peak_context_tokens"] / 3


def test_reward_shaping():
    task = toy_task(2)
    wrong = run(ToyPolicy(p_wrong=1.0), task, "memory")["summary"]
    r, info = compute_reward(wrong)
    assert abs(r - 0.2) < 1e-6 and info["format_score"] == 1.0  # well-formed but wrong
    r_em, _ = compute_reward(wrong, RewardConfig(answer_metric="em", format_weight=0.0))
    assert r_em == 0.0
    # dropping the memory block in memory mode loses the plan: format errors and repeated searches show up
    sloppy = run(ToyPolicy(seed=1, p_malformed=0.5), toy_task(2), "memory")["summary"]
    assert sloppy["format_error_turns"] > 0 and sloppy["n_repeat_search"] > 0
    r2, info2 = compute_reward(sloppy, RewardConfig(repeat_penalty=0.5))
    assert r2 < 1.0 and info2["format_score"] < 1.0
