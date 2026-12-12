"""LLM backends used OUTSIDE of verl training (teacher data generation, pass-rate filtering, evaluation).

Four backends share one `generate(messages) -> LLMOutput` interface:

  ChatLLM      Any OpenAI-compatible chat endpoint. Used for teacher models, hosted or
               self-served. The tool description is appended to the system prompt, and
               structured tool_call / tool messages are flattened to plain text.
  ClaudeLLM    Claude as the teacher, through the Anthropic SDK, with the same flattening.
  TemplateLLM  Renders the prompt locally with the student's chat template, then calls
               vLLM's /v1/completions. This keeps evaluation prompts token-identical to
               what verl feeds the model during training, including tool rendering.
  ScriptedLLM  Offline backend for tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from memsearch import prompts


@dataclass
class LLMOutput:
    """A single generation result."""
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


def flatten_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert structured tool messages to plain chat text (hermes surface form)."""
    out: list[dict[str, str]] = []
    for i, m in enumerate(messages):
        role, content = m["role"], m.get("content") or ""
        if role == "system" and i == 0:
            content += prompts.tools_as_text()
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                call = json.dumps(tc["function"], ensure_ascii=False)
                content += f"\n<tool_call>\n{call}\n</tool_call>"
        if role == "tool":
            role, content = "user", f"<tool_response>\n{content}\n</tool_response>"
        out.append({"role": role, "content": content})
    return out


class _HTTPBase:
    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout: float = 300.0, max_retries: int = 5):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout, headers=self.headers)
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = await self._client.post(self.base_url + path, json=payload)
                if r.status_code == 400:  # e.g. context length exceeded: retrying will not help
                    raise ContextOverflow(r.text[:500])
                r.raise_for_status()
                return r.json()
            except ContextOverflow:
                raise
            except Exception as e:  # noqa: BLE001 - network errors, 429, 5xx
                last = e
                await asyncio.sleep(min(2**attempt, 30) + random.random())
        raise RuntimeError(f"LLM request failed after {self.max_retries} retries: {last}")

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class ContextOverflow(Exception):
    """The server rejected the request (HTTP 400), almost always because the prompt is too long."""


class ChatLLM(_HTTPBase):
    """Backend for any OpenAI-compatible /chat/completions endpoint."""
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 768,
        extra_body: dict[str, Any] | None = None,
        **kw: Any,
    ):
        super().__init__(base_url, api_key, **kw)
        self.model, self.temperature, self.top_p, self.max_tokens = model, temperature, top_p, max_tokens
        self.extra_body = extra_body or {}

    async def generate(self, messages: list[dict[str, Any]]) -> LLMOutput:
        """Generates one assistant message for the given conversation."""
        payload = {
            "model": self.model,
            "messages": flatten_tool_messages(messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        data = await self._post("/chat/completions", payload)
        choice, usage = data["choices"][0], data.get("usage") or {}
        return LLMOutput(
            text=choice["message"].get("content") or "",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )


class ClaudeLLM:
    """Teacher backend for Claude via the official Anthropic SDK (reads ANTHROPIC_API_KEY).

    Current Claude models always think adaptively and reject sampling parameters, so temperature
    and top_p are not sent; thinking depth is set with `effort`. Thinking tokens count against
    max_tokens, so give this backend a larger budget than the visible reply needs.
    """

    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        api_key: str | None = None,
        max_tokens: int = 4096,
        effort: str = "low",
        max_retries: int = 5,
        timeout: float = 300.0,
    ):
        import anthropic

        self.client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=max_retries, timeout=timeout)
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.n_requests = self.input_tokens = self.output_tokens = 0
        # Optional spending cap for this process: once reached, generate() returns an empty reply without calling the API.
        self.max_usd = float(os.environ.get("CLAUDE_MAX_USD", "0") or 0)

    def spent_usd(self) -> float:
        """Estimated spend so far, from the list prices per million tokens."""
        price_in, price_out = self.PRICES.get(self.model, (0.0, 0.0))
        return self.input_tokens / 1e6 * price_in + self.output_tokens / 1e6 * price_out

    PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}

    async def generate(self, messages: list[dict[str, Any]]) -> LLMOutput:
        """Generates one assistant message; the first system message becomes the top-level system prompt."""
        if self.max_usd and self.spent_usd() >= self.max_usd:
            return LLMOutput(text="", prompt_tokens=0, completion_tokens=0, finish_reason="budget_exhausted")
        flat = flatten_tool_messages(messages)
        system = "\n\n".join(m["content"] for m in flat if m["role"] == "system")
        convo = [{"role": m["role"], "content": m["content"]} for m in flat if m["role"] != "system"]
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=convo,
            output_config={"effort": self.effort},
        )
        if "haiku" in self.model:  # Haiku has no server-side refusal fallback
            response = await self.client.messages.create(**kwargs)
        else:  # on a policy refusal, the API retries the request on a fallback model it picks
            response = await self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        self.n_requests += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        usage_log = os.environ.get("CLAUDE_USAGE_LOG")
        if usage_log:  # one line per request, for live cost tracking (e.g. a dashboard)
            with open(usage_log, "a") as f:
                f.write(f"{time.time():.0f} {self.model} {response.usage.input_tokens} {response.usage.output_tokens}\n")
        if response.stop_reason == "refusal":
            text = ""
        else:
            text = "".join(b.text for b in response.content if b.type == "text")
        return LLMOutput(
            text=text,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            finish_reason=response.stop_reason,
        )

    async def aclose(self) -> None:
        """Prints total token usage (for cost tracking) and closes the underlying HTTP client."""
        print(
            f"[claude usage] model={self.model} requests={self.n_requests} "
            f"input_tokens={self.input_tokens} output_tokens={self.output_tokens}",
            flush=True,
        )
        await self.client.close()


class TemplateLLM(_HTTPBase):
    """Render the prompt locally with the student's chat template, then call /v1/completions."""

    def __init__(
        self,
        base_url: str,
        model: str,
        tokenizer_path: str | None = None,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 512,
        chat_template_kwargs: dict[str, Any] | None = None,
        tokenizer: Any = None,
        **kw: Any,
    ):
        super().__init__(base_url, api_key, **kw)
        self.model, self.temperature, self.top_p, self.max_tokens = model, temperature, top_p, max_tokens
        self.chat_template_kwargs = chat_template_kwargs if chat_template_kwargs is not None else {}
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model)
        self.tokenizer = tokenizer

    def render(self, messages: list[dict[str, Any]]) -> str:
        """Renders the conversation into a prompt string using the student's chat template."""
        return self.tokenizer.apply_chat_template(
            messages, tools=prompts.TOOLS, add_generation_prompt=True, tokenize=False, **self.chat_template_kwargs
        )

    async def generate(self, messages: list[dict[str, Any]]) -> LLMOutput:
        """Generates one assistant message via /completions on the locally rendered prompt."""
        payload = {
            "model": self.model,
            "prompt": self.render(messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }
        data = await self._post("/completions", payload)
        choice, usage = data["choices"][0], data.get("usage") or {}
        return LLMOutput(
            text=choice.get("text") or "",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )


class ScriptedLLM:
    """Offline backend for tests: policy(messages) -> text. Token counts are whitespace-word counts."""

    def __init__(self, policy: Callable[[list[dict[str, Any]]], str]):
        self.policy = policy

    async def generate(self, messages: list[dict[str, Any]]) -> LLMOutput:
        """Generates one assistant message by calling the scripted policy."""
        text = self.policy(messages)
        n_prompt = sum(len(json.dumps(m, ensure_ascii=False).split()) for m in messages)
        return LLMOutput(text=text, prompt_tokens=n_prompt, completion_tokens=len(text.split()))

    async def aclose(self) -> None:
        """No-op; present for interface parity with the HTTP backends."""
        return None


def add_llm_args(parser: Any, prefix: str = "") -> None:
    """Shared CLI flags for every script that needs a model endpoint."""
    p = prefix
    parser.add_argument(f"--{p}backend", choices=["chat", "claude", "template", "toy"], default="template")
    parser.add_argument(f"--{p}base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument(f"--{p}model", default="default")
    parser.add_argument(f"--{p}api-key", default=None, help="defaults to $OPENAI_API_KEY or EMPTY")
    parser.add_argument(f"--{p}tokenizer", default=None, help="HF path of the student tokenizer (template backend)")
    parser.add_argument(f"--{p}temperature", type=float, default=0.0)
    parser.add_argument(f"--{p}top-p", type=float, default=1.0)
    parser.add_argument(f"--{p}max-tokens", type=int, default=512)
    parser.add_argument(
        f"--{p}enable-thinking",
        choices=["true", "false", "unset"],
        default="unset",
        help="passed to the chat template (Qwen3 hybrid models need false; *-Instruct-2507 has no such switch)",
    )


def build_llm(args: Any, prefix: str = "") -> Any:
    """Builds an LLM backend from flags registered by add_llm_args()."""
    import os

    g = lambda name: getattr(args, (prefix + name).replace("-", "_"))  # noqa: E731
    backend = g("backend")
    api_key = g("api-key") or os.environ.get("OPENAI_API_KEY", "EMPTY")
    if backend == "toy":
        from memsearch.retrieval.toy import ToyPolicy

        return ScriptedLLM(ToyPolicy(seed=0, p_wrong=0.3, p_malformed=0.1))
    if backend == "claude":
        return ClaudeLLM(g("model"), api_key=g("api-key") or None, max_tokens=g("max-tokens"))
    if backend == "chat":
        return ChatLLM(
            g("base-url"), g("model"), api_key=api_key, temperature=g("temperature"), top_p=g("top-p"),
            max_tokens=g("max-tokens"),
        )
    kwargs = {} if g("enable-thinking") == "unset" else {"enable_thinking": g("enable-thinking") == "true"}
    return TemplateLLM(
        g("base-url"), g("model"), tokenizer_path=g("tokenizer"), api_key=api_key, temperature=g("temperature"),
        top_p=g("top-p"), max_tokens=g("max-tokens"), chat_template_kwargs=kwargs,
    )
