"""Tavily 网络搜索工具

提供基于 Tavily API 的网络搜索能力。
"""

from typing import Any, Dict, Optional

from langchain_core.tools import StructuredTool
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

from agent.config import config
from agent.logger import setup_logger
from agent.tools.base_tool import BaseTool

logger = setup_logger(__name__)


class TavilySearchInput(BaseModel):
    """Tavily 搜索输入参数"""
    query: str = Field(description="搜索查询关键词")


class TavilyWebSearchTool(BaseTool):
    """Tavily 网络搜索工具

    使用 Tavily API 进行网络搜索，支持自定义搜索深度和结果数量。
    """

    def __init__(self, tool_config: Optional[Dict[str, Any]] = None):
        """初始化 Tavily 搜索工具

        Args:
            tool_config: 工具配置，可覆盖默认配置
        """
        super().__init__(tool_config)

        # 使用配置创建搜索实例
        self.search_instance = TavilySearch(
            max_results=self.config.get("max_results", config.tavily.max_results),
            tavily_api_key=config.tavily.api_key,
        )

        logger.info(
            f"Tavily 搜索工具已初始化 (max_results={self.config.get('max_results', config.tavily.max_results)})"
        )

    def _validate_config(self) -> None:
        """验证配置"""
        if not config.tavily.api_key:
            raise ValueError("TAVILY_API_KEY 未配置，请在 .env 文件中设置")

    def get_langchain_tool(self) -> StructuredTool:
        """返回 LangChain 工具实例

        使用 StructuredTool 包装，限制只接受 query 参数，避免日期参数冲突。
        """
        return StructuredTool.from_function(
            func=self.execute,
            name=self.name,
            description=self.description,
            args_schema=TavilySearchInput,
        )

    def execute(self, query: str) -> Any:
        """执行搜索

        Args:
            query: 搜索查询

        Returns:
            搜索结果
        """
        logger.info(f"执行 Tavily 搜索: {query}")
        try:
            result = self.search_instance.invoke(query)
            
            return result
        except Exception as e:
            logger.error(f"Tavily 搜索失败: {str(e)}")
            raise

    @property
    def name(self) -> str:
        """工具名称"""
        return "tavily_search"

    @property
    def description(self) -> str:
        """工具描述"""
        return "使用 Tavily API 进行网络搜索，获取实时信息"
    


