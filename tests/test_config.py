"""配置模块测试"""

import os
from unittest.mock import patch

import pytest

from agent.config import AppConfig, LLMConfig, TavilyConfig


class TestLLMConfig:
    """LLM 配置测试"""

    def test_default_values(self):
        """测试默认值"""
        config = LLMConfig()
        assert config.model == "qwen-plus-latest"
        assert config.temperature == 0.7
        assert config.max_tokens == 2000

    @patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "test_key",
            "DASHSCOPE_BASE_URL": "https://test.com",
            "LLM_MODEL": "test-model",
        },
    )
    def test_from_env(self):
        """测试从环境变量加载"""
        config = LLMConfig.from_env()
        assert config.api_key == "test_key"
        assert config.base_url == "https://test.com"
        assert config.model == "test-model"

    def test_validate_success(self):
        """测试验证成功"""
        config = LLMConfig(api_key="key", base_url="url")
        config.validate()  # 应该不抛出异常

    def test_validate_missing_api_key(self):
        """测试缺少 API key"""
        config = LLMConfig(base_url="url")
        with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
            config.validate()


class TestTavilyConfig:
    """Tavily 配置测试"""

    def test_default_values(self):
        """测试默认值"""
        config = TavilyConfig()
        assert config.max_results == 5
        assert config.search_depth == "basic"

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test_tavily_key"})
    def test_from_env(self):
        """测试从环境变量加载"""
        config = TavilyConfig.from_env()
        assert config.api_key == "test_tavily_key"

    def test_validate_missing_api_key(self):
        """测试缺少 API key"""
        config = TavilyConfig()
        with pytest.raises(ValueError, match="TAVILY_API_KEY"):
            config.validate()


class TestAppConfig:
    """应用配置测试"""

    @patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "test_key",
            "DASHSCOPE_BASE_URL": "https://test.com",
            "TAVILY_API_KEY": "test_tavily_key",
        },
    )
    def test_from_env(self):
        """测试从环境变量加载"""
        config = AppConfig.from_env()
        assert config.llm.api_key == "test_key"
        assert config.tavily.api_key == "test_tavily_key"
        assert config.debug is False
