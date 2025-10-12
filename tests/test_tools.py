"""工具模块测试"""

from unittest.mock import MagicMock, patch

import pytest

from agent.tools import TavilyWebSearchTool


class TestTavilyWebSearchTool:
    """Tavily 搜索工具测试"""

    @patch("agent.tools.tavily_websearch_tool.config")
    def test_init(self, mock_config):
        """测试初始化"""
        mock_config.tavily.api_key = "test_key"
        mock_config.tavily.max_results = 5

        tool = TavilyWebSearchTool()
        assert tool.name == "tavily_search"
        assert tool.description

    @patch("agent.tools.tavily_websearch_tool.config")
    def test_validate_config_missing_key(self, mock_config):
        """测试配置验证失败"""
        mock_config.tavily.api_key = None

        with pytest.raises(ValueError, match="TAVILY_API_KEY"):
            TavilyWebSearchTool()

    @patch("agent.tools.tavily_websearch_tool.config")
    @patch("agent.tools.tavily_websearch_tool.TavilySearch")
    def test_execute(self, mock_search_class, mock_config):
        """测试执行搜索"""
        # 设置 mock
        mock_config.tavily.api_key = "test_key"
        mock_config.tavily.max_results = 5

        mock_search_instance = MagicMock()
        mock_search_instance.invoke.return_value = ["result1", "result2"]
        mock_search_class.return_value = mock_search_instance

        # 创建工具并执行
        tool = TavilyWebSearchTool()
        result = tool.execute("test query")

        # 验证
        mock_search_instance.invoke.assert_called_once_with("test query")
        assert result == ["result1", "result2"]
