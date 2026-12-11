"""Prompts, tool schema and context rendering.

这是 harness 里最核心的 "协议" 文件：模型每一步该输出什么、能看到什么，都在这里定义。
verl 训练（agent loop）、教师造数据、评测三处都 import 这里的函数，保证训练和推理看到的文本完全一致。

每一步模型输出两段：
    <memory> ... </memory>        工作记忆（已查到什么、还缺什么）
    <tool_call> {...} </tool_call>  或  <answer> 1. ... </answer>

两种上下文模式（消融实验只改这一个变量）：
    full    标准多轮对话，历史全部保留（基线，上下文随步数线性增长）
    memory  每步只保留 "任务 + 上一步的 memory + 上一步的检索结果"（MEM1 式，上下文近似常数）
"""

from __future__ import annotations

import json
from typing import Any

SEARCH_TOOL_NAME = "search"

# OpenAI function-calling schema. Qwen 的 chat template 会把它渲染进 system prompt（hermes 格式）。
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

You are given one or more numbered questions. Work step by step. At EVERY step output exactly two blocks and nothing else:

1. <memory> ... </memory>
   Your working memory. For each question, write the facts and intermediate entities you have found so far, the final answer if you already know it, and what is still missing. Keep it short and factual.
2. Exactly ONE action:
   - search:
<tool_call>
{"name": "search", "arguments": {"query": "your query"}}
</tool_call>
   - or the final answers, one numbered line per question:
<answer>
1. answer to question 1
2. answer to question 2
</answer>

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

    记忆模式下历史被丢弃，模型自己数不出已经走了几步，所以必须由 harness 告诉它。
    full 模式也加同样的提示，保证两种模式唯一的差别是上下文管理。
    """
    left = max_turns - steps_used
    if left <= 1:
        return f"[Step {steps_used}/{max_turns} used. The next step is the FINAL step: you must output <answer> now.]"
    return f"[Step {steps_used}/{max_turns} used.]"


def tool_response_text(docs: list[dict[str, Any]], steps_used: int, max_turns: int, max_doc_chars: int = 600) -> str:
    return format_docs(docs, max_doc_chars) + "\n" + budget_hint(steps_used, max_turns)


def memory_state_block(memory: str, query: str, result_text: str) -> str:
    """The only carried-over context in memory mode."""
    mem = memory.strip() or "(empty)"
    return (
        "\n\n---\nEarlier steps are hidden. Below are your latest memory and the latest search result.\n"
        f"<memory>\n{mem}\n</memory>\n"
        f"<search_result query={json.dumps(query, ensure_ascii=False)}>\n{result_text}\n</search_result>"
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
