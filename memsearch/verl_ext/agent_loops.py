"""verl agent loops for the search agent.

SearchAgentLoop (agent_name: search_agent)
    Full-context baseline. Reuses verl's ToolAgentLoop as is: the trajectory is one growing
    token sequence, and tool-response tokens are excluded from the loss via response_mask=0.

MemorySearchAgentLoop (agent_name: mem_search_agent)
    Memory mode. The context is rebuilt at every step from the task, the previous memory and
    the previous search result, so a trajectory is no longer one contiguous sequence but T
    independent (prompt, response) segments.

How memory mode plugs into GRPO:
    run() returns a list[AgentLoopOutput], one per step. verl's v1 trainer computes a single
    advantage from the final segment's reward and broadcasts it to every segment of the
    trajectory (compute_advantage_for_multi_trajectories). The final score of the whole
    trajectory is thus credited to each step's memory and query decision: drop a key fact,
    answer wrongly at the end, and the step that dropped it gets a negative advantage.

Both loops compute the reward themselves (output.reward_score) and bypass verl's reward
loop, because the reward needs text-level trajectory information (per-step format
validity, repeated searches) that is readily available here.
"""

from __future__ import annotations

import json
import time
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall

from memsearch import prompts
from memsearch.episode import Episode, HarnessConfig, Task, summarize, trajectory_from_raw_turns
from memsearch.reward import RewardConfig, compute_reward


def task_from_kwargs(kwargs: dict[str, Any]) -> Task:
    """Builds a Task from the dataset fields verl passes to an agent loop."""
    info = kwargs.get("extra_info") or {}
    return Task(
        id=str(info.get("task_id", info.get("index", ""))),
        questions=[str(q) for q in info["questions"]],
        golden_answers=json.loads(info["golden_answers_json"]),
    )


def _harness_cfg(mode: str, harness: Any, extra_info: dict[str, Any]) -> HarnessConfig:
    h = dict(harness or {})
    return HarnessConfig(
        mode=mode,
        max_doc_chars=int(h.get("max_doc_chars", 600)),
        turns_per_question=int(h.get("turns_per_question", 3)),
        extra_turns=int(h.get("extra_turns", 2)),
        max_turns=int(extra_info["max_turns"]) if extra_info.get("max_turns") else None,
    )


class SearchAgentLoop(ToolAgentLoop):
    """Full-context baseline: ToolAgentLoop + per-sample step budget + in-loop reward."""

    def __init__(self, *args, reward: Any = None, harness: Any = None, turn_max_tokens: int = 512, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_cfg = RewardConfig.from_any(reward)
        self.harness = harness
        self.turn_max_tokens = int(turn_max_tokens)
        self._raw_turns: list[str] = []
        self._search_log: list[dict[str, Any]] = []
        self._max_turns = 0

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        """Runs one rollout and attaches the reward to the output."""
        task = task_from_kwargs(kwargs)
        cfg = _harness_cfg("full", self.harness, kwargs.get("extra_info") or {})
        self._max_turns = cfg.turns_for(task.k)
        self.max_assistant_turns = self._max_turns  # the loop object is created per trajectory
        sampling_params = {**sampling_params, "max_tokens": self.turn_max_tokens}

        output: AgentLoopOutput = await super().run(sampling_params, **kwargs)

        traj = trajectory_from_raw_turns(
            task, "full", self._raw_turns, self._search_log, self._max_turns, cfg.max_doc_chars
        )
        summary = summarize(traj)
        summary["peak_context_tokens"] = len(output.prompt_ids) + len(output.response_ids)
        reward, info = compute_reward(summary, self.reward_cfg)
        output.reward_score = reward
        output.extra_fields["reward_extra_info"] = info
        return output

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        # SearchTool reads these two attributes (step budget hint + search log)
        agent_data._search_log = self._search_log
        agent_data._max_turns = self._max_turns
        return await super()._handle_pending_state(agent_data, sampling_params)

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        ids = list(agent_data.response_ids)
        text = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(ids, skip_special_tokens=False))
        self._raw_turns.append(text)
        return state


class MemorySearchAgentLoop(ToolAgentLoop):
    """MEM1-style memory agent: context is rebuilt every step, one AgentLoopOutput per step."""

    # we never append tool turns to generated tokens, so no continuous-token boundary check is needed
    merges_context_messages = False

    def __init__(self, *args, reward: Any = None, harness: Any = None, turn_max_tokens: int = 512, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_cfg = RewardConfig.from_any(reward)
        self.harness = harness
        self.turn_max_tokens = int(turn_max_tokens)

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        """Runs one rollout and returns one output per step; the last one carries the reward."""
        task = task_from_kwargs(kwargs)
        cfg = _harness_cfg("memory", self.harness, kwargs.get("extra_info") or {})
        ep = Episode(task, cfg)

        request_id = uuid4().hex
        agent_data = AgentData(
            messages=[], image_data=None, video_data=None, audio_data=None, mm_processor_kwargs=None,
            metrics={}, request_id=request_id, tools_kwargs=kwargs.get("tools_kwargs", {}),
        )
        agent_data._search_log = []
        agent_data._max_turns = ep.max_turns

        sampling_params = {**sampling_params, "max_tokens": min(self.turn_max_tokens, self.response_length)}
        if self.tool_parser.stop_token_ids:
            stop = list(set((sampling_params.get("stop_token_ids") or []) + self.tool_parser.stop_token_ids))
            sampling_params["stop_token_ids"] = stop

        outputs: list[AgentLoopOutput] = []
        gen_time, tool_time, num_preempted = 0.0, 0.0, 0
        while not ep.done:
            # 1) rebuild the context from scratch: this is where old history gets dropped
            prompt_ids = await self.ct_build_initial_tokens(ep.messages(), tools=self.tool_schemas)

            # 2) generate one step
            t0 = time.perf_counter()
            out = await self.server_manager.generate(
                request_id=request_id, prompt_ids=prompt_ids, sampling_params=sampling_params
            )
            gen_time += time.perf_counter() - t0
            num_preempted += out.num_preempted or 0
            token_ids = list(out.token_ids)[: self.response_length]
            if not token_ids:
                break
            text = await self.loop.run_in_executor(
                None, lambda ids=token_ids: self.tokenizer.decode(ids, skip_special_tokens=False)
            )
            ep.observe(text, prompt_tokens=len(prompt_ids), completion_tokens=len(token_ids))
            agent_data.assistant_turns += 1

            outputs.append(
                AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=token_ids,
                    response_mask=[1] * len(token_ids),
                    response_logprobs=list(out.log_probs)[: len(token_ids)] if out.log_probs else None,
                    num_turns=2,
                    metrics={},
                    extra_fields={**out.extra_fields, "turn_scores": [], "tool_rewards": []},
                )
            )

            # 3) execute the search (if any) through the same verl tool as the baseline
            if ep.pending_query is not None:
                t0 = time.perf_counter()
                call = FunctionCall(
                    name=prompts.SEARCH_TOOL_NAME,
                    arguments=json.dumps({"query": ep.pending_query}, ensure_ascii=False),
                )
                n_before = len(agent_data._search_log)
                await self._call_tool(call, agent_data.tools_kwargs, agent_data)
                log = agent_data._search_log
                ep.add_search_result(log[-1]["docs"] if len(log) > n_before else [])
                agent_data.user_turns += 1
                tool_time += time.perf_counter() - t0

        if not outputs:
            return []

        summary = summarize(ep.to_dict())
        reward, info = compute_reward(summary, self.reward_cfg)
        num_turns = agent_data.assistant_turns + agent_data.user_turns + 1
        for o in outputs:
            o.num_turns = num_turns
        final = outputs[-1]
        final.metrics.generate_sequences = gen_time
        final.metrics.tool_calls = tool_time
        final.metrics.num_preempted = num_preempted
        final.reward_score = reward
        final.extra_fields["reward_extra_info"] = info
        return outputs
