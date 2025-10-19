"""LLM 工厂类

提供统一的 LLM 实例创建和管理，支持绑定/不绑定工具的不同场景。
"""

from typing import List, Optional, Union
from enum import Enum

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from agent.config import config
from agent.logger import setup_logger

logger = setup_logger(__name__)


class LLMType(str, Enum):
    """LLM 类型枚举"""

    # 绑定工具的 LLM（用于主 Agent 节点，自动判断工具调用）
    WITH_TOOLS = "with_tools"

    # 不绑定工具的 LLM（用于分析、生成结论等辅助节点）
    WITHOUT_TOOLS = "without_tools"


class LLMFactory:
    """LLM 工厂类

    统一管理 LLM 实例的创建，支持：
    1. 绑定工具的 LLM（自动判断工具调用）
    2. 不绑定工具的 LLM（纯文本生成）
    """

    _instances = {}  # 缓存已创建的实例

    @classmethod
    def create_llm(
        cls,
        llm_type: LLMType = LLMType.WITHOUT_TOOLS,
        tools: Optional[List[Union[BaseTool, any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> BaseChatModel:
        """创建 LLM 实例

        Args:
            llm_type: LLM 类型（WITH_TOOLS 或 WITHOUT_TOOLS）
            tools: 工具列表（仅当 llm_type=WITH_TOOLS 时使用）
            temperature: 温度参数，None 时使用配置默认值
            max_tokens: 最大 token 数，None 时使用配置默认值
            model: 模型名称，None 时使用配置默认值
            **kwargs: 其他 ChatOpenAI 参数

        Returns:
            配置好的 LLM 实例
        """
        # 使用配置或参数值
        actual_temperature = temperature if temperature is not None else config.llm.temperature
        actual_max_tokens = max_tokens if max_tokens is not None else config.llm.max_tokens
        actual_model = model if model is not None else config.llm.model

        # 根据类型处理 model_kwargs
        model_kwargs = kwargs.pop("model_kwargs", {})

        if llm_type == LLMType.WITHOUT_TOOLS:
            # 强制禁用工具调用（通过 API 参数约束）
            model_kwargs["tool_choice"] = "none"
            logger.debug("已设置 tool_choice=none，禁用工具调用")

        # 创建基础 LLM
        llm = ChatOpenAI(
            model=actual_model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            temperature=actual_temperature,
            max_tokens=actual_max_tokens,
            model_kwargs=model_kwargs,
            **kwargs
        )

        # 根据类型处理
        if llm_type == LLMType.WITH_TOOLS:
            if not tools:
                logger.warning("LLM 类型为 WITH_TOOLS，但未提供工具列表")
                return llm

            # 绑定工具
            llm_with_tools = llm.bind_tools(tools, tool_choice="required")
            logger.info(
                f"创建绑定工具的 LLM (model={actual_model}, "
                f"temperature={actual_temperature}, "
                f"tools={len(tools)})"
            )
            return llm_with_tools

        else:  # WITHOUT_TOOLS
            logger.info(
                f"创建不绑定工具的 LLM (model={actual_model}, "
                f"temperature={actual_temperature}, "
                f"tool_choice=none)"
            )
            return llm

    @classmethod
    def create_agent_llm(cls, tools: List[Union[BaseTool, any]], **kwargs) -> BaseChatModel:
        """创建绑定工具的 Agent LLM（快捷方法）

        Args:
            tools: 工具列表
            **kwargs: 其他 LLM 参数

        Returns:
            绑定了工具的 LLM 实例
        """
        return cls.create_llm(
            llm_type=LLMType.WITH_TOOLS,
            tools=tools,
            **kwargs
        )

    @classmethod
    def create_analysis_llm(cls, temperature: float = 0.7, **kwargs) -> BaseChatModel:
        """创建分析用 LLM（快捷方法）

        用于分析、总结、评估等不需要工具调用的场景。

        Args:
            temperature: 温度参数，默认 0.7
            **kwargs: 其他 LLM 参数

        Returns:
            不绑定工具的 LLM 实例
        """
        return cls.create_llm(
            llm_type=LLMType.WITHOUT_TOOLS,
            temperature=temperature,
            tools=None,
            **kwargs
        )

    @classmethod
    def create_generation_llm(cls, temperature: float = 0.3, max_tokens: int = 1000, **kwargs) -> BaseChatModel:
        """创建生成用 LLM（快捷方法）

        用于生成结论、报告等需要稳定输出的场景。

        Args:
            temperature: 温度参数，默认 0.3（更稳定）
            max_tokens: 最大 token 数，默认 1000
            **kwargs: 其他 LLM 参数

        Returns:
            不绑定工具的 LLM 实例
        """
        return cls.create_llm(
            llm_type=LLMType.WITHOUT_TOOLS,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
