"""Prompts, tool schema and context rendering.

This module is the protocol of the harness: it defines what the model emits and what it
sees at every step. Training (verl agent loops), teacher data generation and evaluation
all import from here, so the text seen in training and at inference is identical.

Every step, the model emits two blocks:
    <memory> ... </memory>          Working memory: what is known, what is still missing.
    <tool_call> {...} </tool_call>  or  <answer> 1. ... </answer>

Two context modes. This is the single variable the ablation changes:
    full    Standard multi-turn conversation with the whole history kept. Baseline;
            context grows linearly with the number of steps.
    memory  Each step keeps only the task, the previous memory and the previous search
            result (MEM1-style). Context stays roughly constant.
"""

from __future__ import annotations

import json
from typing import Any

SEARCH_TOOL_NAME = "search"

# OpenAI function-calling schema. Qwen's chat template renders it into the system prompt (hermes format).
SEARCH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SEARCH_TOOL_NAME,
        "description": "Search Wikipedia passages. Returns the top passages for the query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short, specific search query (entity names plus key words).",
                }
            },
            "required": ["query"],
        },
    },
}
TOOLS = [SEARCH_TOOL_SCHEMA]

_COMMON_RULES = """You answer questions by searching Wikipedia with the `search` tool.

You are given one or more numbered questions. Work step by step. At EVERY step your whole output is a <memory> block followed by exactly ONE action block. Write the tags literally. Do not number the blocks, do not label them, and write nothing before, between or after them.

<memory> is your working memory. For each question, write the facts and intermediate entities you have found so far, the final answer if you already know it, and what is still missing. Keep it short and factual.

The action block is either a search or the final answers.

A step that searches looks exactly like this:
<memory>
Q1: need the founder of Acme Corp, then the founder's birthplace. Nothing found yet.
</memory>
<tool_call>
{"name": "search", "arguments": {"query": "Acme Corp founder"}}
</tool_call>

A step that gives the final answers (one numbered line per question) looks exactly like this:
<memory>
Q1: Acme Corp was founded by Jane Doe, born in Springfield. Done.
</memory>
<answer>
1. Springfield
</answer>

A search is only executed when it is a JSON object inside <tool_call> tags as shown. Plain text such as "search: Acme Corp founder" does nothing and counts as a format error.

Rules:
- Only one search per step. Do not repeat a query you already tried; rephrase it instead.
- Multi-hop questions need several searches: find the bridge entity first, then search for it.
- Final answers must be short: an entity name, a date, a number, or yes/no. No explanations.
- Give <answer> only when every question is resolved or you are told it is the final step. If something is still unknown at the final step, give your best guess."""

_FULL_NOTE = """
- The whole conversation stays visible to you, but still keep <memory> up to date."""

_MEMORY_NOTE = """
- IMPORTANT: earlier steps are NOT shown to you again. At each step you only see the questions, your latest <memory>, and the latest search result. Anything you do not copy into <memory> is lost forever, so carry over every fact and every finished answer you still need."""


def system_prompt(mode: str) -> str:
    """Returns the system prompt for the given context mode ("full" or "memory")."""
    assert mode in ("full", "memory"), mode
    return _COMMON_RULES + (_MEMORY_NOTE if mode == "memory" else _FULL_NOTE)


def tools_as_text() -> str:
    """Tool description appended to the system prompt for chat APIs that do not take `tools`
    (teacher models). Mirrors what Qwen's chat template renders."""
    return (
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        + "\n".join(json.dumps(t, ensure_ascii=False) for t in TOOLS)
        + "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
        'within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, '
        '"arguments": <args-json-object>}\n</tool_call>'
    )


def task_text(questions: list[str]) -> str:
    """Renders the numbered question list that opens the user message."""
    k = len(questions)
    head = "Answer the following question." if k == 1 else f"Answer all of the following {k} questions."
    return head + "\n" + "\n".join(f"{i + 1}. {q.strip()}" for i, q in enumerate(questions))


def format_docs(docs: list[dict[str, Any]], max_doc_chars: int = 600) -> str:
    """Render retrieved passages. Same string is used as tool response (full) and in the state block (memory)."""
    if not docs:
        return "No results found."
    lines = []
    for i, d in enumerate(docs):
        text = " ".join(str(d.get("text", "")).split())
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars] + "..."
        title = str(d.get("title", "")).strip()
        lines.append(f"[{i + 1}] {title}: {text}" if title else f"[{i + 1}] {text}")
    return "\n".join(lines)


def budget_hint(steps_used: int, max_turns: int) -> str:
    """Tell the model how much budget is left.

    In memory mode the history is dropped, so the model cannot count its own steps and the
    harness has to tell it. Full mode gets the same hint so that context management stays
    the only difference between the two modes.
    """
    left = max_turns - steps_used
    if left <= 1:
        return f"[Step {steps_used}/{max_turns} used. The next step is the FINAL step: you must output <answer> now.]"
    return f"[Step {steps_used}/{max_turns} used.]"


def tool_response_text(docs: list[dict[str, Any]], steps_used: int, max_turns: int, max_doc_chars: int = 600) -> str:
    """Renders a tool response: retrieved passages followed by the step-budget hint."""
    return format_docs(docs, max_doc_chars) + "\n" + budget_hint(steps_used, max_turns)


def memory_state_block(memory: str, query: str, result_text: str) -> str:
    """The only carried-over context in memory mode.

    The result is wrapped in <tool_response>, the same tag Qwen's template uses in full mode.
    A custom <search_result> tag made the base model answer with <search>query</search>
    instead of a <tool_call> block.
    """
    mem = memory.strip() or "(empty)"
    return (
        "\n\n---\nEarlier steps are hidden. Below are your latest memory and the response to your latest search.\n"
        f"<memory>\n{mem}\n</memory>\n"
        f"Your latest search query: {json.dumps(query, ensure_ascii=False)}\n"
        f"<tool_response>\n{result_text}\n</tool_response>"
    )


def canonical_assistant_text(memory: str, action: str, query: str | None, answers: list[str] | None) -> str:
    """Canonical raw text of one assistant step; equals what Qwen's template renders for
    content + tool_calls, so SFT targets and RL rollouts share one surface form."""
    head = f"<memory>\n{memory.strip()}\n</memory>"
    if action == "search":
        call = json.dumps({"name": SEARCH_TOOL_NAME, "arguments": {"query": query}}, ensure_ascii=False)
        return f"{head}\n<tool_call>\n{call}\n</tool_call>"
    lines = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(answers or []))
    return f"{head}\n<answer>\n{lines}\n</answer>"


def assistant_message(memory: str, action: str, query: str | None, answers: list[str] | None) -> dict[str, Any]:
    """Structured assistant message (content + tool_calls) for chat templates / SFT parquet."""
    if action == "search":
        return {
            "role": "assistant",
            "content": f"<memory>\n{memory.strip()}\n</memory>",
            "tool_calls": [
                {"type": "function", "function": {"name": SEARCH_TOOL_NAME, "arguments": {"query": query}}}
            ],
        }
    return {"role": "assistant", "content": canonical_assistant_text(memory, "answer", None, answers)}
