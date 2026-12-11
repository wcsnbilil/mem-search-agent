"""Parse one assistant step into (memory, action).

Semantics mirror verl's HermesToolParser: if a valid tool call is present, the step is a
search. Otherwise the step is terminal: an <answer> block counts as answering, and
anything else is a format error that yields empty answers.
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

# Format error codes. Shared by the format reward and by bad-case analysis.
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
    """Structured view of one assistant step.

    Attributes:
        memory: Contents of the <memory> block, or "" if absent.
        action: "search", "answer", or "none".
        query: The search query when action is "search".
        answer_block: Raw contents of <answer> when action is "answer".
        errors: Format error codes found in this step; empty when well-formed.
    """
    memory: str = ""
    action: str = "none"  # "search" | "answer" | "none"
    query: str | None = None
    answer_block: str | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def format_ok(self) -> bool:
        """Whether the step has no format errors."""
        return not self.errors

    def to_dict(self) -> dict:
        """Returns a JSON-serializable dict."""
        return asdict(self)


def parse_step(text: str) -> ParsedStep:
    """Parses the raw text of one assistant step.

    A valid search tool call takes precedence over an <answer> block, matching the
    behavior of verl's tool agent loop. Parsing never raises; problems are reported
    through `errors`.
    """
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
