"""配置管理模块

集中管理项目配置，支持环境变量和默认值。
"""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


@dataclass
class LLMConfig:
    """LLM 配置"""

    model: str = "qwen-plus-latest"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 20000

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """从环境变量创建配置"""
        return cls(
            model=os.getenv("LLM_MODEL", cls.model),
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("DASHSCOPE_BASE_URL"),
            temperature=float(os.getenv("LLM_TEMPERATURE", str(cls.temperature))),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", str(cls.max_tokens))),
        )

    def validate(self) -> None:
        """验证配置有效性"""
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY 未配置，请在 .env 文件中设置")
        if not self.base_url:
            raise ValueError("DASHSCOPE_BASE_URL 未配置，请在 .env 文件中设置")


@dataclass
class TavilyConfig:
    """Tavily 搜索配置"""

    api_key: Optional[str] = None
    max_results: int = 5
    search_depth: str = "basic"  # basic 或 advanced

    @classmethod
    def from_env(cls) -> "TavilyConfig":
        """从环境变量创建配置"""
        return cls(
            api_key=os.getenv("TAVILY_API_KEY"),
            max_results=int(os.getenv("TAVILY_MAX_RESULTS", str(cls.max_results))),
            search_depth=os.getenv("TAVILY_SEARCH_DEPTH", cls.search_depth),
        )

    def validate(self) -> None:
        """验证配置有效性"""
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY 未配置，请在 .env 文件中设置")

@dataclass
class ZenRowsConfig:
    """ZenRows 网页抓取配置"""

    api_key: Optional[str] = None
    timeout: int = 30
    js_render: bool = False  # 默认不启用 JavaScript 渲染

    @classmethod
    def from_env(cls) -> "ZenRowsConfig":
        """从环境变量创建配置"""
        return cls(
            api_key=os.getenv("ZENROWS_API_KEY"),
            timeout=int(os.getenv("ZENROWS_TIMEOUT", str(cls.timeout))),
            js_render=os.getenv("ZENROWS_JS_RENDER", "false").lower() == "true",
        )

    def validate(self) -> None:
        """验证配置有效性"""
        if not self.api_key:
            raise ValueError("ZENROWS_API_KEY 未配置，请在 .env 文件中设置")


@dataclass
class CheckpointConfig:
    """Checkpoint 检查点配置"""

    thread_id: str = "1"

    @classmethod
    def from_env(cls) -> "CheckpointConfig":
        """从环境变量获取"""
        return cls(
            thread_id=os.getenv("CHECKPOINT_THREAD_ID", cls.thread_id)
        )

    def to_dict(self) -> dict:
        """转换为 configurable 字典格式"""
        return {"configurable": {"thread_id": self.thread_id}}


@dataclass
class AppConfig:
    """应用配置"""

    llm: LLMConfig
    tavily: TavilyConfig
    zenrows: ZenRowsConfig
    checkpoint: CheckpointConfig
    debug: bool = False
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "AppConfig":
        """从环境变量创建配置"""
        return cls(
            llm=LLMConfig.from_env(),
            tavily=TavilyConfig.from_env(),
            zenrows=ZenRowsConfig.from_env(),
            checkpoint=CheckpointConfig.from_env(),
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )

    def validate(self) -> None:
        """验证所有配置"""
        self.llm.validate()
        self.tavily.validate()
        self.zenrows.validate()


# 全局配置实例
config = AppConfig.from_env()
