"""LLM 工厂测试"""

import pytest
from unittest.mock import Mock, patch
from langchain_openai import ChatOpenAI

from agent.llm_factory import LLMFactory, LLMType
from agent.config import config


@pytest.fixture
def mock_config():
    """模拟配置"""
    config.llm.api_key = "test_key"
    config.llm.base_url = "https://test.api.com"
    config.llm.model = "test-model"
    config.llm.temperature = 0.7
    config.llm.max_tokens = 2000


def test_create_llm_without_tools(mock_config):
    """测试创建不绑定工具的 LLM"""
    llm = LLMFactory.create_llm(llm_type=LLMType.WITHOUT_TOOLS)

    assert isinstance(llm, ChatOpenAI)
    assert not hasattr(llm, "tools")


def test_create_llm_with_tools(mock_config):
    """测试创建绑定工具的 LLM"""
    from agent.tools import TimeTool

    # 使用真实工具进行测试
    time_tool = TimeTool()
    tools = [time_tool.get_langchain_tool()]

    llm = LLMFactory.create_llm(
        llm_type=LLMType.WITH_TOOLS,
        tools=tools
    )

    # 绑定工具后应该返回 RunnableBinding 对象
    assert llm is not None


def test_create_agent_llm(mock_config):
    """测试创建 Agent LLM（快捷方法）"""
    from agent.tools import TimeTool

    # 使用真实工具进行测试
    time_tool = TimeTool()
    tools = [time_tool.get_langchain_tool()]

    llm = LLMFactory.create_agent_llm(tools=tools)

    assert llm is not None


def test_create_analysis_llm(mock_config):
    """测试创建分析 LLM（快捷方法）"""
    llm = LLMFactory.create_analysis_llm(temperature=0.5)

    assert isinstance(llm, ChatOpenAI)


def test_create_generation_llm(mock_config):
    """测试创建生成 LLM（快捷方法）"""
    llm = LLMFactory.create_generation_llm(
        temperature=0.3,
        max_tokens=1000
    )

    assert isinstance(llm, ChatOpenAI)


def test_create_llm_custom_parameters(mock_config):
    """测试使用自定义参数创建 LLM"""
    llm = LLMFactory.create_llm(
        llm_type=LLMType.WITHOUT_TOOLS,
        temperature=0.9,
        max_tokens=500,
        model="custom-model"
    )

    assert isinstance(llm, ChatOpenAI)


def test_without_tools_llm_disables_tool_calling(mock_config):
    """测试不绑定工具的 LLM 强制禁用工具调用"""
    llm = LLMFactory.create_llm(llm_type=LLMType.WITHOUT_TOOLS)

    # 验证 model_kwargs 中设置了 tool_choice=none
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_kwargs.get("tool_choice") == "none"


def test_analysis_llm_disables_tool_calling(mock_config):
    """测试分析 LLM 强制禁用工具调用"""
    llm = LLMFactory.create_analysis_llm(temperature=0.7)

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_kwargs.get("tool_choice") == "none"


def test_generation_llm_disables_tool_calling(mock_config):
    """测试生成 LLM 强制禁用工具调用"""
    llm = LLMFactory.create_generation_llm(temperature=0.3, max_tokens=1000)

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_kwargs.get("tool_choice") == "none"
