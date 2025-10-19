"""网页抓取工具

使用 ZenRows 抓取完整网页内容并提取结构化信息。
"""

import requests
import trafilatura
from bs4 import BeautifulSoup
from typing import Dict, Optional

from agent.tools.base_tool import BaseTool
from agent.config import config
from agent.logger import setup_logger

logger = setup_logger(__name__, level=config.log_level)


class WebScraperTool(BaseTool):
    """网页抓取工具

    功能:
    1. 使用 ZenRows API 抓取完整网页 HTML
    2. 提取正文内容（使用 trafilatura）
    3. 提取元信息（标题、来源、发布时间）

    属性:
        api_key: ZenRows API 密钥
        timeout: 请求超时时间（秒）
        js_render: 是否启用 JavaScript 渲染
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[int] = None,
        js_render: Optional[bool] = None,
    ):
        """初始化网页抓取工具

        Args:
            api_key: ZenRows API 密钥，默认从配置读取
            timeout: 请求超时时间，默认从配置读取
            js_render: 是否启用 JavaScript 渲染，默认从配置读取
        """
        self.api_key = api_key or config.zenrows.api_key
        self.timeout = timeout or config.zenrows.timeout
        self.js_render = js_render or config.zenrows.js_render

        # 验证配置
        self._validate_config()

        logger.info(
            f"WebScraperTool 初始化成功 "
            f"(timeout={self.timeout}s, js_render={self.js_render})"
        )

    def _validate_config(self) -> None:
        """验证配置有效性"""
        if not self.api_key:
            raise ValueError("ZenRows API key 未配置")

    def get_langchain_tool(self):
        """获取 LangChain 工具实例

        注意: 此工具不直接绑定到 LLM，而是在 deep_verify_node 中调用
        """
        # 不需要返回 LangChain 工具，因为这是内部工具
        raise NotImplementedError(
            "WebScraperTool 是内部工具，不需要绑定到 LLM"
        )

    def fetch_html(self, url: str) -> str:
        """使用 ZenRows 抓取网页 HTML

        Args:
            url: 目标网页 URL

        Returns:
            完整的 HTML 内容

        Raises:
            requests.RequestException: 请求失败
        """
        params = {
            "url": url,
            "apikey": self.api_key,
        }

        # 如果是 JS 渲染的网站，启用 ZenRows 的 js_render
        if self.js_render:
            params["js_render"] = "true"

        logger.info(f"开始抓取: {url}")

        try:
            resp = requests.get(
                "https://api.zenrows.com/v1/",
                params=params,
                timeout=self.timeout,
            )
            resp.raise_for_status()

            logger.info(f"抓取成功: {url} (大小: {len(resp.text)} 字符)")
            return resp.text

        except requests.Timeout:
            logger.error(f"抓取超时: {url}")
            raise
        except requests.RequestException as e:
            logger.error(f"抓取失败: {url}, 错误: {str(e)}")
            raise

    def extract_main_text(self, html: str) -> Optional[str]:
        """提取网页正文

        Args:
            html: HTML 内容

        Returns:
            提取的正文文本，失败返回 None
        """
        try:
            text = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
            )

            if text:
                logger.debug(f"正文提取成功 (长度: {len(text)} 字符)")
            else:
                logger.warning("正文提取失败，返回 None")

            return text

        except Exception as e:
            logger.error(f"正文提取异常: {str(e)}")
            return None

    def extract_meta_info(self, html: str) -> Dict[str, Optional[str]]:
        """提取网页元信息

        Args:
            html: HTML 内容

        Returns:
            包含 title, source, publish_time 的字典
        """
        soup = BeautifulSoup(html, "lxml")
        meta = {}

        # 提取标题
        title = soup.find("h1") or soup.find("title")
        meta["title"] = title.get_text(strip=True) if title else None

        # 提取来源
        source = soup.find(string=lambda x: x and "来源" in x)
        meta["source"] = source.strip().replace("来源：", "") if source else None

        # 提取发布时间
        time_meta = (
            soup.find("meta", {"property": "article:published_time"})
            or soup.find("meta", {"name": "pubdate"})
        )
        meta["publish_time"] = (
            time_meta["content"] if time_meta and time_meta.has_attr("content") else None
        )

        logger.debug(f"元信息提取: {meta}")
        return meta

    def execute(self, url: str) -> Dict[str, Optional[str]]:
        """执行完整的网页抓取和信息提取

        这是主入口函数，执行完整的抓取流程。

        Args:
            url: 目标网页 URL

        Returns:
            包含以下字段的字典:
            - url: 原始 URL
            - title: 网页标题
            - source: 来源/发布者
            - publish_time: 发布时间
            - content: 正文内容

        Raises:
            requests.RequestException: 网络请求失败
        """
        logger.info(f"执行网页抓取: {url}")

        # 1. 抓取 HTML
        html = self.fetch_html(url)

        # 2. 提取正文
        content = self.extract_main_text(html)

        # 3. 提取元信息
        meta = self.extract_meta_info(html)

        # 4. 组装结果
        result = {
            "url": url,
            "title": meta.get("title"),
            "source": meta.get("source"),
            "publish_time": meta.get("publish_time"),
            "content": content,
        }

        logger.info(
            f"抓取完成: {url} "
            f"(标题: {result['title'][:30] if result['title'] else 'N/A'}...)"
        )

        return result

    @property
    def name(self) -> str:
        """工具名称"""
        return "web_scraper"

    @property
    def description(self) -> str:
        """工具描述"""
        return (
            "抓取网页完整内容并提取结构化信息 "
            "(标题、来源、发布时间、正文)。"
        )
