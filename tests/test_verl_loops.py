"""Integration test against the real verl classes (CPU only, fake LLM server, toy retriever).

Skipped automatically when verl is not installed.
"""

import json

import pytest

pytest.importorskip("verl")

from omegaconf import OmegaConf  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap  # noqa: E402
from verl.experimental.agent_loop.tools.tool_registry import initialize_tools_from_config  # noqa: E402
from verl.workers.rollout.replica import TokenOutput  # noqa: E402

from helpers import chatml_to_messages, make_toy_tokenizer  # noqa: E402
from memsearch import prompts  # noqa: E402
from memsearch.data.build_rl import to_row  # noqa: E402
from memsearch.episode import HarnessConfig  # noqa: E402
from memsearch.retrieval.toy import TOY_QUESTIONS, ToyPolicy  # noqa: E402
from memsearch.verl_ext.agent_loops import MemorySearchAgentLoop, SearchAgentLoop  # noqa: E402


class FakeServer:
    """Stands in for verl's LLMServerClient: decodes the prompt, asks ToyPolicy, returns token ids."""

    def __init__(self, tokenizer, policy):
        self.tokenizer, self.policy, self.prompts, self.max_tokens = tokenizer, policy, [], []

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        text = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        self.prompts.append(text)
        self.max_tokens.append(sampling_params.get("max_tokens"))
        reply = self.policy(chatml_to_messages(text))
        ids = self.tokenizer.encode(reply, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        return TokenOutput(token_ids=ids, log_probs=[-0.1] * len(ids), num_preempted=0,
                           extra_fields={"min_global_steps": 0, "max_global_steps": 0})


def make_loop(cls, tokenizer, policy, tmp_path, response_length):
    tool_cfg = tmp_path / "tool.yaml"
    tool_cfg.write_text(
        "tools:\n  - class_name: memsearch.verl_ext.search_tool.SearchTool\n"
        "    config: {type: native, retrieval_service_url: toy, topk: 3}\n"
    )
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 16000,
                    "response_length": response_length,
                    "full_determinism": False,
                    "multi_turn": {
                        "max_user_turns": None, "max_assistant_turns": None, "max_parallel_calls": 1,
                        "max_tool_response_length": 4000, "tool_response_truncate_side": "right",
                        "format": "hermes",
                    },
                }
            },
            "data": {"truncation": "error"},
        }
    )
    server = FakeServer(tokenizer, policy)
    loop = cls(
        trainer_config=DictConfigWrap(config), server_manager=server, tokenizer=tokenizer, processor=None,
        dataset_cls=None, data_config=DictConfigWrap(config.data), hf_model_type=None,
        tools=ToolListWrap(initialize_tools_from_config(str(tool_cfg))),
        reward=OmegaConf.create({"answer_metric": "f1", "format_weight": 0.2}),
        harness=OmegaConf.create({"turns_per_question": 3, "extra_turns": 2}),
        turn_max_tokens=512, name="x",
    )
    return loop, server


def dataset_kwargs(mode, k=2):
    qs = TOY_QUESTIONS[:k]
    task = {"id": "t", "questions": [q["question"] for q in qs], "golden_answers": [q["golden_answers"] for q in qs]}
    row = to_row(task, mode, "train", 0, HarnessConfig())
    return {"raw_prompt": row["prompt"], "extra_info": row["extra_info"], "tools_kwargs": {}}


async def test_tool_schema_matches_prompts(tmp_path):
    loop, _ = make_loop(MemorySearchAgentLoop, make_toy_tokenizer(), ToyPolicy(), tmp_path, 1024)
    # verl renders this schema into the system prompt; eval renders prompts.TOOLS. They must be identical.
    assert json.dumps(loop.tool_schemas) == json.dumps(prompts.TOOLS)


async def test_memory_loop_returns_one_output_per_step(tmp_path):
    tok = make_toy_tokenizer()
    loop, server = make_loop(MemorySearchAgentLoop, tok, ToyPolicy(), tmp_path, response_length=1024)
    outputs = await loop.run({"temperature": 1.0}, **dataset_kwargs("memory", k=2))

    assert len(outputs) == 5  # 2 questions x 2 hops + final answer
    assert all(o.response_mask == [1] * len(o.response_ids) for o in outputs)
    assert all(len(o.response_logprobs) == len(o.response_ids) for o in outputs)
    assert all(o.reward_score is None for o in outputs[:-1])
    final = outputs[-1]
    assert final.reward_score == 1.0
    info = final.extra_fields["reward_extra_info"]
    assert info["em"] == 1.0 and info["n_search"] == 4.0 and info["format_error_rate"] == 0.0
    assert all(isinstance(v, float) for v in info.values())
    assert server.max_tokens == [512] * 5

    # old history is really gone: step 4's prompt holds step 3's memory/result but not step 1's query
    p1, p4 = server.prompts[0], server.prompts[3]
    assert "<tool_response>" not in p1 and "<tool_response>" in p4 and "Step counter: 3" in p4 and "Step counter: 1" not in p4
    assert "[Step 3/8 used.]" in p4
    # context does not grow with the number of steps
    lens = [len(o.prompt_ids) for o in outputs]
    assert max(lens[1:]) < 1.3 * min(lens[1:])
    # serialisable the way the v1 trainer does it
    for o in outputs:
        d = o.as_dict()
        assert d["prompts"].ndim == 1 and d["responses"].shape == d["response_mask"].shape
    assert outputs[-1].as_dict()["rm_scores"][-1] == 1.0


async def test_memory_loop_wrong_answers_get_format_reward_only(tmp_path):
    loop, _ = make_loop(MemorySearchAgentLoop, make_toy_tokenizer(), ToyPolicy(p_wrong=1.0), tmp_path, 1024)
    outputs = await loop.run({"temperature": 1.0}, **dataset_kwargs("memory", k=1))
    assert abs(outputs[-1].reward_score - 0.2) < 1e-6


async def test_full_loop_single_growing_sequence(tmp_path):
    tok = make_toy_tokenizer()
    loop, server = make_loop(SearchAgentLoop, tok, ToyPolicy(), tmp_path, response_length=20000)
    out = await loop.run({"temperature": 1.0}, **dataset_kwargs("full", k=2))

    assert out.reward_score == 1.0
    info = out.extra_fields["reward_extra_info"]
    assert info["em"] == 1.0 and info["n_search"] == 4.0 and info["n_turns"] == 5.0
    # tool responses are masked out of the loss, model tokens are not
    assert 0 < sum(out.response_mask) < len(out.response_mask)
    text = tok.decode(out.response_ids, skip_special_tokens=False)
    assert text.count("<tool_response>") == 4 and "[Step 4/8 used.]" in text
    # the baseline context keeps growing: last prompt contains the first query's result
    assert "Step counter: 1" in server.prompts[-1] and server.prompts[-1].count("<tool_response>") == 4
    assert info["peak_context_tokens"] == len(out.prompt_ids) + len(out.response_ids)


async def test_full_loop_respects_per_sample_budget(tmp_path):
    tok = make_toy_tokenizer()
    loop, _ = make_loop(SearchAgentLoop, tok, ToyPolicy(), tmp_path, response_length=20000)
    kwargs = dataset_kwargs("full", k=2)
    kwargs["extra_info"]["max_turns"] = 3  # too small for 4 hops: the toy policy answers at the final step
    out = await loop.run({"temperature": 1.0}, **kwargs)
    info = out.extra_fields["reward_extra_info"]
    assert info["n_turns"] == 3.0 and info["answered"] == 1.0 and info["em"] == 0.5
