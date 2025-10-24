import asyncio

from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue

from src.pubmed_agent import PubMedAgent, DEFAULT_CONFIG_PATH, PubMedAgentExecutor


def test_agent_interface():
    agent = PubMedAgent(config_path=None)
    assert hasattr(agent, "invoke"), "Agent should have an invoke method"


def test_bad_invoke():
    agent = PubMedAgent(config_path=DEFAULT_CONFIG_PATH)
    response = asyncio.run(agent.invoke("今天天气如何"))
    assert "抱歉，我只能帮助查找最新的科学研究摘要" in response


def test_good_invoke():
    agent = PubMedAgent(config_path=DEFAULT_CONFIG_PATH)
    response = asyncio.run(agent.invoke("给我关于合成生物学的最新研究，只要一篇"))
    assert "根据我在 PubMed 上的搜索" in response


def test_executor_interface():
    agent = PubMedAgent(config_path=None)
    executor = PubMedAgentExecutor(agent=agent)
    assert hasattr(executor, "execute"), "Executor should have an execute method"
    assert hasattr(executor, "cancel"), "Executor should have a cancel method"
    assert hasattr(executor, "agent"), "Executor should have an agent attribute"


def test_executor_bad_execute():
    agent = PubMedAgent(config_path=DEFAULT_CONFIG_PATH)
    executor = PubMedAgentExecutor(agent=agent)
    context = RequestContext()

    context.input_text = "今天天气如何"
    event_queue = EventQueue()
    async def run_test():
        await executor.execute(context, event_queue)
    response = asyncio.run(run_test())
    assert "抱歉，我只能帮助查找最新的科学研究摘要" in response


def test_agent_card_identity_and_url_are_correct():
    pass

