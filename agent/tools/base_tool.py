"""工具基类

定义统一的工具接口规范。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseTool(ABC):
    """工具基类

    所有自定义工具都应继承此类并实现必要的方法。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """初始化工具

        Args:
            config: 工具配置参数
        """
        self.config = config or {}
        self._validate_config()

    @abstractmethod
    def _validate_config(self) -> None:
        """验证配置有效性

        子类应实现此方法来验证必需的配置项。
        """
        pass

    @abstractmethod
    def get_langchain_tool(self) -> Any:
        """返回 LangChain 工具实例

        Returns:
            LangChain 兼容的工具对象
        """
        pass

    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """执行工具操作

        Args:
            *args: 位置参数
            **kwargs: 关键字参数

        Returns:
            工具执行结果
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称"""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述"""
        pass