"""verl tool: local Wikipedia search backed by the retrieval service.

在 configs/search_tool.yaml 里注册。verl 每个 AgentLoopWorker 进程加载一次工具，所有轨迹共用，
所以 HTTP 客户端和查询缓存都放在工具实例上。
"""

from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from memsearch import prompts
from memsearch.retrieval.client import build_retriever_client


class SearchTool(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None = None):
        # 工具 schema 只在 memsearch/prompts.py 里定义一次，yaml 里不用再写
        schema = tool_schema or OpenAIFunctionToolSchema.model_validate(prompts.SEARCH_TOOL_SCHEMA)
        super().__init__(config, schema)
        self.topk = int(config.get("topk", 3))
        self.max_doc_chars = int(config.get("max_doc_chars", 600))
        self.client = build_retriever_client(config.get("retrieval_service_url", "http://127.0.0.1:8000"))

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        query = parameters.get("query") if isinstance(parameters, dict) else None
        if not isinstance(query, str) or not query.strip():
            return ToolResponse(text='Error: `query` must be a non-empty string.'), 0.0, {}
        docs = (await self.client.search([query.strip()], self.topk))[0]

        # agent loop 在 agent_data 上挂了搜索日志和步数预算（见 agent_loops.py）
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
