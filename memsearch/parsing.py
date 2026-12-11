"""Parse one assistant step into (memory, action).

和 verl 的 HermesToolParser 保持同一语义：只要解析出合法的 tool_call 就执行搜索；
否则这一步就是终止步（有 <answer> 算作答，没有就算格式错误导致的空答）。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from memsearch.prompts import SEARCH_TOOL_NAME

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_MEMORY = re.compile(r"<memory>(.*?)</memory>", re.DOTALL)
_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_SPECIAL = re.compile(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>")

# format error codes (bad-case 分析和格式奖励都用这套编码)
E_NO_MEMORY = "no_memory"
E_EMPTY_MEMORY = "empty_memory"
E_BAD_TOOL_JSON = "bad_tool_json"
E_UNKNOWN_TOOL = "unknown_tool"
E_EMPTY_QUERY = "empty_query"
E_MULTI_ACTION = "multi_action"
E_NO_ACTION = "no_action"
E_TRUNCATED = "truncated"


@dataclass
class ParsedStep:
    memory: str = ""
    action: str = "none"  # "search" | "answer" | "none"
    query: str | None = None
    answer_block: str | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def format_ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return asdict(self)


def parse_step(text: str) -> ParsedStep:
    text = _SPECIAL.sub("", text or "")
    text = _THINK.sub("", text)  # tolerate thinking models; reasoning is not part of the protocol
    step = ParsedStep()

    m = _MEMORY.search(text)
    if m is None:
        step.errors.append(E_NO_MEMORY)
    else:
        step.memory = m.group(1).strip()
        if not step.memory:
            step.errors.append(E_EMPTY_MEMORY)

    calls = _TOOL_CALL.findall(text)
    answers = _ANSWER.findall(text)
    if len(calls) + len(answers) > 1:
        step.errors.append(E_MULTI_ACTION)

    # an opened but never closed block means the generation was cut off by max_tokens
    if text.count("<tool_call>") > len(calls) or text.count("<answer>") > len(answers) or (
        text.count("<memory>") > len(_MEMORY.findall(text))
    ):
        step.errors.append(E_TRUNCATED)

    for raw in calls:
        try:
            obj = json.loads(raw)
            name, args = obj["name"], obj["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
        except Exception:
            step.errors.append(E_BAD_TOOL_JSON)
            continue
        if name != SEARCH_TOOL_NAME:
            step.errors.append(E_UNKNOWN_TOOL)
            continue
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str) or not query.strip():
            step.errors.append(E_EMPTY_QUERY)
            continue
        step.action, step.query = "search", query.strip()
        break

    if step.action != "search":
        if answers:
            step.action, step.answer_block = "answer", answers[0].strip()
        else:
            step.errors.append(E_NO_ACTION)
    return step
