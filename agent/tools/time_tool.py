"""时间工具

提供获取当前时间的能力。
"""

from datetime import datetime
from typing import Any, Optional, Dict

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.logger import setup_logger
from agent.tools.base_tool import BaseTool

logger = setup_logger(__name__)


class TimeInput(BaseModel):
    """时间工具输入参数"""

    timezone: Optional[str] = Field(
        default="Asia/Shanghai",
        description="时区，默认为 Asia/Shanghai（北京时间）"
    )


class TimeTool(BaseTool):
    """时间工具

    获取当前日期和时间信息。
    """

    def __init__(self, tool_config: Optional[Dict[str, Any]] = None):
        """初始化时间工具

        Args:
            tool_config: 工具配置（可选）
        """
        super().__init__(tool_config)
        logger.info("时间工具已初始化")

    def _validate_config(self) -> None:
        """验证配置

        时间工具不需要特殊配置。
        """
        pass

    def get_langchain_tool(self) -> StructuredTool:
        """返回 LangChain 工具实例"""
        return StructuredTool.from_function(
            func=self.execute,
            name=self.name,
            description=self.description,
            args_schema=TimeInput,
        )

    def execute(self, timezone: str = "Asia/Shanghai") -> str:
        """执行时间查询

        Args:
            timezone: 时区（暂未实现，保留参数）

        Returns:
            格式化的时间字符串
        """
        try:
            now = datetime.now()

            # 格式化输出
            result = {
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M:%S"),
                "weekday": now.strftime("%A"),
                "timezone": timezone,
                "timestamp": now.timestamp(),
            }

            formatted = (
                f"当前时间: {result['date']} {result['time']} ({result['weekday']})\n"
                f"时区: {result['timezone']}\n"
                f"Unix 时间戳: {result['timestamp']}"
            )

            logger.info(f"查询时间: {result['date']} {result['time']}")
            return formatted

        except Exception as e:
            logger.error(f"获取时间失败: {str(e)}")
            return f"获取时间失败: {str(e)}"

    @property
    def name(self) -> str:
        """工具名称"""
        return "get_current_time"

    @property
    def description(self) -> str:
        """工具描述"""
        return "获取当前日期和时间信息，包括日期、时间、星期和时间戳"
