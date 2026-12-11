"""verl tool: local Wikipedia search backed by the retrieval service.

Registered in configs/search_tool.yaml. verl loads tools once per AgentLoopWorker process
and shares them across trajectories, so the HTTP client and query cache live on the tool
instance.
"""

from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from memsearch import prompts
from memsearch.retrieval.client import build_retriever_client


class SearchTool(BaseTool):
    """verl tool that searches Wikipedia through the retrieval service."""
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None = None):
        # The tool schema is defined once in memsearch/prompts.py; the YAML does not repeat it.
        schema = tool_schema or OpenAIFunctionToolSchema.model_validate(prompts.SEARCH_TOOL_SCHEMA)
        super().__init__(config, schema)
        self.topk = int(config.get("topk", 3))
        self.max_doc_chars = int(config.get("max_doc_chars", 600))
        self.client = build_retriever_client(config.get("retrieval_service_url", "http://127.0.0.1:8000"))

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Runs one search and returns the rendered passages as the tool response."""
        agent_data = kwargs.get("agent_data")
        query = parameters.get("query") if isinstance(parameters, dict) else None
        if not isinstance(query, str) or not query.strip():
            return ToolResponse(text='Error: `query` must be a non-empty string.'), 0.0, {}
        docs = (await self.client.search([query.strip()], self.topk))[0]

        # The agent loop attaches the search log and step budget to agent_data (see agent_loops.py).
        log = getattr(agent_data, "_search_log", None)
        if log is not None:
            log.append({"query": query.strip(), "docs": docs})
        max_turns = getattr(agent_data, "_max_turns", None)
        if max_turns:
            steps_used = int(getattr(agent_data, "assistant_turns", 0))
            text = prompts.tool_response_text(docs, steps_used, int(max_turns), self.max_doc_chars)
        else:
            text = prompts.format_docs(docs, self.max_doc_chars)
        return ToolResponse(text=text), 0.0, {}
