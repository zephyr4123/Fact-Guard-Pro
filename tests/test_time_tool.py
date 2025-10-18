"""时间工具测试"""

import pytest
from agent.tools.time_tool import TimeTool


def test_time_tool_initialization():
    """测试时间工具初始化"""
    tool = TimeTool()
    assert tool.name == "get_current_time"
    assert "时间" in tool.description


def test_time_tool_execute():
    """测试时间工具执行"""
    tool = TimeTool()
    result = tool.execute()

    # 验证返回结果包含关键信息
    assert "当前时间:" in result
    assert "时区:" in result
    assert "Unix 时间戳:" in result


def test_time_tool_langchain():
    """测试 LangChain 工具接口"""
    tool = TimeTool()
    langchain_tool = tool.get_langchain_tool()

    # 验证工具可调用
    result = langchain_tool.invoke({"timezone": "Asia/Shanghai"})
    assert isinstance(result, str)
    assert "当前时间:" in result


def test_time_tool_different_timezone():
    """测试不同时区参数"""
    tool = TimeTool()
    result = tool.execute(timezone="America/New_York")

    # 验证时区参数被正确传递
    assert "America/New_York" in result
