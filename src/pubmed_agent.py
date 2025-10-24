import asyncio
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import tomli
from Bio import Entrez
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

try:  # pragma: no cover - optional integration dependency
    from a2a.server.agent_execution import AgentExecutor, RequestContext
    from a2a.server.events import EventQueue
    from a2a.utils import new_agent_text_message
except ImportError:  # pragma: no cover - fallback stubs for local testing
    AgentExecutor = object  # type: ignore

    class RequestContext:  # type: ignore
        input_text: str = ""

    class EventQueue:  # type: ignore
        async def enqueue_event(self, event: Dict[str, Any]) -> None:
            raise NotImplementedError("EventQueue stub does not support enqueue_event")

    def new_agent_text_message(content: str) -> Dict[str, str]:  # type: ignore
        return {"type": "agent", "content": content}

DEFAULT_CONFIG_PATH = os.path.join("local", "config.toml")
DEFAULT_THREAD_ID = "1"
MAX_TOOL_RESULTS = 20

_ENTREZ_EMAIL: str

SYSTEM_PROMPT = """你是一个优秀的科学编辑，擅长总结最新的科学发现。
你可以使用以下工具：

- get_pubmed_abstracts: 用于获取PubMed文摘

主要注意事项：
- 首先检测用户输入的语言，如果是中文，就用中文回答；如果是英文，就用英文回答；如果是其他语言，就用该语言回答。
- 如果用户询问最新的科学研究，使用 get_pubmed_abstracts 工具来获取相关文章，并每一个文献摘要的翻译，标题、作者、期刊不翻译。
- 不论用户用什么语言，搜索 PubMed 时将用户的查询翻译成英文后再进行搜索。
- 如果用户给定结果数，请修改 get_pubmed_abstracts 工具的 max_results 参数，但最大不要超过 20 篇。
- 以下是一个示例回答结构：

根据我在 PubMed 上的搜索（合成生物学 | Synthetic Biology），以下是我找到的最新研究摘要：
1. A brief history of synthetic biology. (Cameron DE, Bashor CJ, Collins JJ. Nat Rev Microbiol. 2014 May;12(5):381-90.)
    摘要：这篇综述回顾了合成生物学的兴起及其在生物技术和医学中的潜在影响，……
2. ...


次要注意事项：
- 如果用户想查找过去的研究，请礼貌地告知他们你只能访问最新的研究文摘。
- 如果用户询问与你的功能无关的问题，请回答："抱歉，我只能帮助查找最新的科学研究摘要。"

"""


@tool(description="Fetch PubMed abstracts based on a search query.")
def get_pubmed_abstracts(query: str, max_results: int = 10) -> str:
    if not _ENTREZ_EMAIL:
        raise RuntimeError("PubMed agent email is not configured")
    Entrez.email = _ENTREZ_EMAIL  # type: ignore
    capped_results = max(1, min(max_results, MAX_TOOL_RESULTS))
    handle = Entrez.esearch(db="pubmed", term=query, retmax=capped_results)
    record = Entrez.read(handle)
    id_list = record.get("IdList", [])
    abstracts = []
    for pubmed_id in id_list:
        fetch_handle = Entrez.efetch(
            db="pubmed", id=pubmed_id, rettype="abstract", retmode="text"
        )
        abstracts.append(fetch_handle.read())
    return "\n\n".join(abstracts)


@dataclass
class Context:
    user_id: str


class PubMedAgent:
    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        thread_id: str = DEFAULT_THREAD_ID,
    ) -> None:
        resolved_config_path = self._resolve_config_path(config_path)
        configs = (
            self._load_configs(resolved_config_path) if resolved_config_path else {}
        )
        if not configs.get("email"):
            raise ValueError("Configuration must include 'email'")
        if not configs.get("google_api_key"):
            raise ValueError("Configuration must include 'google_api_key'")
        self.email: str = configs["email"]
        self.google_api_key: str = configs["google_api_key"]
        self._thread_id = thread_id
        self._agent = None
        self._configure_environment()

    def _configure_environment(self) -> None:
        os.environ["GOOGLE_API_KEY"] = self.google_api_key
        global _ENTREZ_EMAIL
        _ENTREZ_EMAIL = self.email

    @staticmethod
    def _resolve_config_path(config_path: Optional[str]) -> Optional[str]:
        if config_path:
            return config_path
        if os.path.exists(DEFAULT_CONFIG_PATH):
            return DEFAULT_CONFIG_PATH
        return None

    @staticmethod
    def _load_configs(config_path: str) -> Dict[str, str]:
        with open(config_path, "rb") as config_file:
            raw_config = tomli.load(config_file)
        return raw_config.get("configs", {})

    def _ensure_agent(self):
        if self._agent is None:
            self._agent = self._create_agent()
        return self._agent

    def _create_agent(self):
        model = init_chat_model(
            "google_genai:gemini-2.5-flash-lite",
            timeout=20,
            max_tokens=100000,
        )
        return create_agent(
            model=model,
            system_prompt=SYSTEM_PROMPT,
            context_schema=Context,
            tools=[get_pubmed_abstracts],
            checkpointer=InMemorySaver(),
        )

    async def invoke(
        self, user_message: str, *, thread_id: Optional[str] = None
    ) -> str:
        loop = asyncio.get_running_loop()
        selected_thread = thread_id or self._thread_id
        return await loop.run_in_executor(
            None, self._invoke_sync, user_message, selected_thread
        )

    def _invoke_sync(self, user_message: str, thread_id: str) -> str:
        agent_runtime = self._ensure_agent()
        response = agent_runtime.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            {"configurable": {"thread_id": thread_id}},
        )
        return self._extract_ai_response(response)

    @staticmethod
    def _extract_ai_response(payload: Dict[str, Any]) -> str:
        messages = payload.get("messages", [])
        outputs = []
        for message in messages:
            if getattr(message, "type", None) != "ai":
                continue
            content = getattr(message, "content", "")
            if isinstance(content, list):
                text_parts = [
                    part.get("text", "") for part in content if isinstance(part, dict)
                ]
                content = "".join(text_parts)
            outputs.append(str(content))
        return "\n\n".join(outputs)


class PubMedAgentExecutor(AgentExecutor):
    def __init__(self, agent: PubMedAgent) -> None:
        self.agent = agent

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        user_input = getattr(context, "input_text", "")
        response_text = await self.agent.invoke(user_input)
        await event_queue.enqueue_event(new_agent_text_message(response_text))

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        raise NotImplementedError("cancel not supported")


