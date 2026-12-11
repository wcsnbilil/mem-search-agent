"""Text-level episode state machine: the harness core.

An Episode is the full interaction for one task (k questions). It has three jobs:
  1. messages()           Builds the context the model sees at this step. This is the
                          only place where the "full" and "memory" modes differ.
  2. observe(raw_output)  Parses the model output and decides whether to continue.
  3. add_search_result()  Writes retrieval results back into the state.

It knows nothing about tokens or about how the model is invoked, so the same logic is
reused by:
  - the verl agent loops (training rollouts),
  - teacher trajectory generation and pass-rate filtering,
  - offline evaluation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from memsearch import prompts
from memsearch.parsing import ParsedStep, parse_step
from memsearch.scoring import normalize_answer, parse_answers, score_question

_TOOL_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


@dataclass
class Task:
    """A unit of work: k questions answered in a single episode.

    Attributes:
        id: Unique task id.
        questions: The k question strings, in the order they are presented.
        golden_answers: For each question, the list of accepted answer aliases.
        sources: For each question, the dataset it came from. May be empty.
        meta: Free-form metadata (for example the ids of the source questions).
    """
    id: str
    questions: list[str]
    golden_answers: list[list[str]]
    sources: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def k(self) -> int:
        """Number of questions in the task."""
        return len(self.questions)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        """Builds a Task from a dict produced by to_dict() or by the compose step."""
        return cls(
            id=str(d["id"]),
            questions=list(d["questions"]),
            golden_answers=[list(g) for g in d["golden_answers"]],
            sources=list(d.get("sources") or []),
            meta=dict(d.get("meta") or {}),
        )


@dataclass
class HarnessConfig:
    """Harness settings that define what an episode looks like.

    Attributes:
        mode: Context mode, "memory" or "full".
        topk: Passages returned per search.
        max_doc_chars: Per-passage character cap when rendering search results.
        turns_per_question: Step budget granted per question.
        extra_turns: Step budget granted on top of the per-question budget.
        max_turns_cap: Upper bound on the computed step budget.
        max_turns: Explicit step budget; overrides the computed one when set.
        max_context_tokens: Prompt-token limit above which an episode is ended as overflowed.
    """
    mode: str = "memory"  # "memory" | "full"
    topk: int = 3
    max_doc_chars: int = 600
    # The step budget scales linearly with k: a multi-hop question takes 2-3 searches on average.
    turns_per_question: int = 3
    extra_turns: int = 2
    max_turns_cap: int = 64
    max_turns: int | None = None  # explicit override (e.g. from dataset extra_info)
    # In full mode, an episode is terminated as overflowed once the prompt exceeds this many
    # tokens. Used in evaluation to model a real context-window limit.
    max_context_tokens: int | None = None

    def turns_for(self, k: int) -> int:
        """Returns the step budget for a task with k questions."""
        if self.max_turns:
            return int(self.max_turns)
        return min(self.turns_per_question * k + self.extra_turns, self.max_turns_cap)


@dataclass
class Turn:
    """One assistant step and, if it was a search, the retrieval result that followed."""
    step: int
    raw: str
    memory: str
    action: str
    query: str | None
    answer_block: str | None
    errors: list[str]
    docs: list[dict[str, Any]] = field(default_factory=list)
    result_text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Episode:
    """State machine for one task.

    Typical use::

        ep = Episode(task, cfg)
        while not ep.done:
            out = await llm.generate(ep.messages())
            ep.observe(out.text)
            if ep.pending_query is not None:
                ep.add_search_result(await search(ep.pending_query))
    """
    def __init__(self, task: Task, cfg: HarnessConfig):
        assert cfg.mode in ("full", "memory")
        self.task = task
        self.cfg = cfg
        self.max_turns = cfg.turns_for(task.k)
        self.turns: list[Turn] = []
        self.stop_reason: str | None = None  # answer | no_action | max_turns | context_overflow
        self._pending_search = False

    # ------------------------------------------------------------------ context
    def messages(self) -> list[dict[str, Any]]:
        """Returns the chat messages the model should see at the current step.

        In memory mode this is always [system, user], with the previous memory and search
        result appended to the user message. In full mode it is the whole conversation.
        """
        sys_msg = {"role": "system", "content": prompts.system_prompt(self.cfg.mode)}
        task = prompts.task_text(self.task.questions)
        if self.cfg.mode == "memory":
            if self.turns:
                last = self.turns[-1]
                task += prompts.memory_state_block(last.memory, last.query or "", last.result_text)
            return [sys_msg, {"role": "user", "content": task}]

        msgs: list[dict[str, Any]] = [sys_msg, {"role": "user", "content": task}]
        for t in self.turns:
            if t.action != "search":
                msgs.append({"role": "assistant", "content": t.raw})
                continue
            # Match verl's ToolAgentLoop: strip the tool-call text from `content` and carry
            # the call in the structured `tool_calls` field.
            msgs.append(
                {
                    "role": "assistant",
                    "content": _TOOL_CALL.sub("", t.raw).strip(),
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": prompts.SEARCH_TOOL_NAME, "arguments": {"query": t.query}},
                        }
                    ],
                }
            )
            msgs.append({"role": "tool", "content": t.result_text})
        return msgs

    # ------------------------------------------------------------------ transitions
    @property
    def done(self) -> bool:
        """Whether the episode has ended."""
        return self.stop_reason is not None

    @property
    def pending_query(self) -> str | None:
        """The query awaiting execution, or None if the last step was not a search."""
        return self.turns[-1].query if self._pending_search else None

    def observe(
        self, raw: str, prompt_tokens: int | None = None, completion_tokens: int | None = None
    ) -> ParsedStep:
        """Records one assistant step and advances the state.

        Args:
            raw: Raw text generated by the model for this step.
            prompt_tokens: Size of the prompt for this step, if known.
            completion_tokens: Number of generated tokens, if known.

        Returns:
            The parsed step. If it is a search and budget remains, `pending_query` is set
            and the caller must follow up with add_search_result().
        """
        assert not self.done and not self._pending_search
        p = parse_step(raw)
        self.turns.append(
            Turn(
                step=len(self.turns) + 1,
                raw=raw,
                memory=p.memory,
                action=p.action,
                query=p.query,
                answer_block=p.answer_block,
                errors=list(p.errors),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )
        if p.action == "search":
            if len(self.turns) >= self.max_turns:
                self.stop_reason = "max_turns"  # budget used up without answering
            else:
                self._pending_search = True
        elif p.action == "answer":
            self.stop_reason = "answer"
        else:
            self.stop_reason = "no_action"
        return p

    def add_search_result(self, docs: list[dict[str, Any]]) -> str:
        """Attaches retrieval results to the pending search step.

        Args:
            docs: Retrieved passages, each a dict with "title" and "text".

        Returns:
            The rendered tool-response text, including the step-budget hint.
        """
        assert self._pending_search
        turn = self.turns[-1]
        turn.docs = docs
        turn.result_text = prompts.tool_response_text(docs, len(self.turns), self.max_turns, self.cfg.max_doc_chars)
        self._pending_search = False
        return turn.result_text

    def mark_overflow(self) -> None:
        """Ends the episode because the context exceeded the model's limit."""
        self.stop_reason = "context_overflow"
        self._pending_search = False

    # ------------------------------------------------------------------ results
    def final_answers(self) -> list[str]:
        """Returns exactly k answers parsed from the final step; missing ones are empty strings."""
        block = self.turns[-1].answer_block if self.turns and self.turns[-1].action == "answer" else None
        return parse_answers(block, self.task.k)

    def to_dict(self) -> dict[str, Any]:
        """Returns the full trajectory as a JSON-serializable dict."""
        return {
            "task": self.task.to_dict(),
            "mode": self.cfg.mode,
            "max_turns": self.max_turns,
            "stop_reason": self.stop_reason,
            "final_answers": self.final_answers(),
            "turns": [asdict(t) for t in self.turns],
        }


def summarize(traj: dict[str, Any]) -> dict[str, Any]:
    """Answer + process metrics of one trajectory dict (Episode.to_dict())."""
    task, turns = traj["task"], traj["turns"]
    k = len(task["questions"])
    per_q = [score_question(a, g) for a, g in zip(traj["final_answers"], task["golden_answers"])]

    queries = [normalize_answer(t["query"]) for t in turns if t["action"] == "search" and t["query"]]
    n_search = len(queries)
    n_repeat = n_search - len(set(queries))
    n_bad = sum(1 for t in turns if t["errors"])
    ctx = [(t.get("prompt_tokens") or 0) + (t.get("completion_tokens") or 0) for t in turns]
    answered = traj["stop_reason"] == "answer"
    n_given = sum(1 for a in traj["final_answers"] if a.strip())
    return {
        "k": k,
        "em": sum(s["em"] for s in per_q) / k,
        "f1": sum(s["f1"] for s in per_q) / k,
        "cem": sum(s["cem"] for s in per_q) / k,
        "all_correct": float(all(s["em"] == 1.0 for s in per_q)),
        "per_question": per_q,
        "answered": float(answered),
        "answer_complete": float(answered and n_given == k),
        "n_turns": len(turns),
        "n_search": n_search,
        "n_repeat_search": n_repeat,
        "repeat_search_rate": n_repeat / n_search if n_search else 0.0,
        "format_error_turns": n_bad,
        "format_error_rate": n_bad / len(turns) if turns else 1.0,
        "peak_context_tokens": max(ctx) if ctx else 0,
        "total_prompt_tokens": sum((t.get("prompt_tokens") or 0) for t in turns),
        "stop_reason": traj["stop_reason"],
    }


def trajectory_from_raw_turns(
    task: Task,
    mode: str,
    raw_turns: list[str],
    search_log: list[dict[str, Any]],
    max_turns: int,
    max_doc_chars: int = 600,
) -> dict[str, Any]:
    """Rebuild a trajectory dict after the fact from raw assistant texts + executed searches.

    Used for verl's full mode, where ToolAgentLoop drives the conversation itself. Once the
    rollout finishes, each step's raw output is aligned with the search log so the same
    summarize() and reward code applies.
    """
    turns: list[dict[str, Any]] = []
    log = list(search_log)
    for i, raw in enumerate(raw_turns):
        p = parse_step(raw)
        docs: list[dict[str, Any]] = []
        if p.action == "search" and log and i < len(raw_turns) - 1:
            docs = log.pop(0).get("docs", [])
        turns.append(
            asdict(
                Turn(
                    step=i + 1, raw=raw, memory=p.memory, action=p.action, query=p.query,
                    answer_block=p.answer_block, errors=list(p.errors), docs=docs,
                    result_text=prompts.format_docs(docs, max_doc_chars) if docs else "",
                )
            )
        )
    last = turns[-1] if turns else None
    if last is None:
        stop, block = "no_action", None
    elif last["action"] == "answer":
        stop, block = "answer", last["answer_block"]
    elif last["action"] == "search":
        stop, block = "max_turns", None
    else:
        stop, block = "no_action", None
    return {
        "task": task.to_dict(),
        "mode": mode,
        "max_turns": max_turns,
        "stop_reason": stop,
        "final_answers": parse_answers(block, task.k),
        "turns": turns,
    }
