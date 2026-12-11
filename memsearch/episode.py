"""Text-level episode state machine: the harness core.

一个 Episode = 一个任务（k 个问题）的完整交互过程。它只做三件事：
  1. messages()            给出模型这一步该看到的上下文（full / memory 两种模式的差别只在这里）
  2. observe(raw_output)   解析模型输出，决定继续搜索还是结束
  3. add_search_result()   把检索结果写回状态

它不关心 token、不关心模型怎么被调用，所以同一份逻辑可以被三处复用：
  - verl 的 agent loop（训练时的 rollout）
  - 教师模型造 SFT 轨迹 / 基座模型通过率过滤
  - 离线评测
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
    id: str
    questions: list[str]
    golden_answers: list[list[str]]
    sources: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.questions)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        return cls(
            id=str(d["id"]),
            questions=list(d["questions"]),
            golden_answers=[list(g) for g in d["golden_answers"]],
            sources=list(d.get("sources") or []),
            meta=dict(d.get("meta") or {}),
        )


@dataclass
class HarnessConfig:
    mode: str = "memory"  # "memory" | "full"
    topk: int = 3
    max_doc_chars: int = 600
    # 步数预算随问题数线性增长：多跳题平均 2~3 次搜索
    turns_per_question: int = 3
    extra_turns: int = 2
    max_turns_cap: int = 64
    max_turns: int | None = None  # explicit override (e.g. from dataset extra_info)
    # full 模式下上下文超过这个 token 数就判定为溢出并终止（评测时用，模拟真实的上下文窗口限制）
    max_context_tokens: int | None = None

    def turns_for(self, k: int) -> int:
        if self.max_turns:
            return int(self.max_turns)
        return min(self.turns_per_question * k + self.extra_turns, self.max_turns_cap)


@dataclass
class Turn:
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
            # 与 verl ToolAgentLoop 一致：content 去掉 tool_call 文本，tool_calls 用结构化字段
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
        return self.stop_reason is not None

    @property
    def pending_query(self) -> str | None:
        return self.turns[-1].query if self._pending_search else None

    def observe(
        self, raw: str, prompt_tokens: int | None = None, completion_tokens: int | None = None
    ) -> ParsedStep:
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
        assert self._pending_search
        turn = self.turns[-1]
        turn.docs = docs
        turn.result_text = prompts.tool_response_text(docs, len(self.turns), self.max_turns, self.cfg.max_doc_chars)
        self._pending_search = False
        return turn.result_text

    def mark_overflow(self) -> None:
        self.stop_reason = "context_overflow"
        self._pending_search = False

    # ------------------------------------------------------------------ results
    def final_answers(self) -> list[str]:
        block = self.turns[-1].answer_block if self.turns and self.turns[-1].action == "answer" else None
        return parse_answers(block, self.task.k)

    def to_dict(self) -> dict[str, Any]:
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

    用在 verl 的 full 模式：那里对话由 ToolAgentLoop 自己推进，我们只在结束后把每一步的原始输出
    和搜索日志对齐，复用同一套 summarize / reward。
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
