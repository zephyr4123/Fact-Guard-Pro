"""深度验证分析器

封装 LLM 驱动的深度验证分析逻辑。
"""

from typing import Dict, List, Optional
from langchain_core.messages import SystemMessage, HumanMessage

from agent.tools import WebScraperTool
from agent.llm_factory import LLMFactory
from agent.logger import setup_logger
from agent.config import config

logger = setup_logger(__name__, level=config.log_level)


class DeepVerifier:
    """深度验证分析器

    功能:
    1. 抓取完整网页内容
    2. 分析来源可信度
    3. 对比 Tavily snippet 与完整正文
    4. 生成结构化验证报告

    使用方式:
        verifier = DeepVerifier()
        report = verifier.verify(
            url="https://example.com",
            tavily_snippet="...",
            claim="..."
        )
    """

    def __init__(self):
        """初始化深度验证器"""
        self.scraper = WebScraperTool()
        logger.info("DeepVerifier 初始化成功")

    def analyze_credibility(
        self,
        source: Optional[str],
        publish_time: Optional[str],
        title: Optional[str],
        claim: str,
        time_info: str,
    ) -> str:
        """分析来源可信度

        使用 LLM 评估网页来源的权威性和时效性。

        Args:
            source: 来源/发布者
            publish_time: 发布时间
            title: 网页标题
            claim: 原始声明

        Returns:
            可信度分析文本
        """
        logger.info("开始分析来源可信度")

        system_prompt = """你是一名专业的事实核查分析师。
你的任务是评估信息来源的可信度。

评估标准:
1. **权威性**: 来源是否为权威机构（政府、学术、主流媒体）
2. **时效性**: 发布时间是否与声明时效性匹配
3. **相关性**: 内容标题是否与待核查声明相关

请提供简洁的可信度评估（2-3 句话）。"""

        user_prompt = f"""请评估以下来源的可信度:

当前时间: {time_info}

**待核查声明**: {claim}

**来源信息**:
- 来源: {source or '未知'}
- 发布时间: {publish_time or '未知'}
- 标题: {title or '未知'}

请给出可信度评估。"""

        try:
            llm = LLMFactory.create_analysis_llm(temperature=0.3)
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]

            response = llm.invoke(messages)
            result = response.content

            logger.info("可信度分析完成")
            return result

        except Exception as e:
            logger.error(f"可信度分析失败: {str(e)}")
            return f"⚠️ 分析失败: {str(e)}"

    def compare_snippet_vs_full(
        self,
        tavily_snippet: str,
        full_content: Optional[str],
        claim: str,
        time_info: str,
    ) -> str:
        """对比 Tavily snippet 与完整正文

        检测是否存在断章取义、遗漏限定条件等问题。

        Args:
            tavily_snippet: Tavily 搜索返回的摘要
            full_content: 完整网页正文
            claim: 原始声明

        Returns:
            一致性检查结果
        """
        logger.info("开始对比 snippet 与完整正文")

        if not full_content:
            return "⚠️ 无法提取完整正文，跳过一致性检查"

        system_prompt = """你是一名专业的事实核查分析师。
你的任务是对比搜索引擎摘要与完整网页正文，检测是否存在信息失真。

检测重点:
1. **断章取义**: 摘要是否遗漏重要限定条件
2. **时效性错误**: 正文是否包含更新或更正
3. **立场偏见**: 摘要是否只展示了部分观点

请提供简洁的一致性分析（2-3 句话）。"""

        user_prompt = f"""请对比以下摘要与完整正文:

当前时间: {time_info}

**待核查声明**: {claim}

**搜索引擎摘要**:
{tavily_snippet}

**完整网页正文**（前 1500 字符）:
{full_content[:1500]}...

请分析摘要与正文是否一致，是否存在断章取义或信息失真。"""

        try:
            llm = LLMFactory.create_analysis_llm(temperature=0.3)
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]

            response = llm.invoke(messages)
            result = response.content

            logger.info("一致性检查完成")
            return result

        except Exception as e:
            logger.error(f"一致性检查失败: {str(e)}")
            return f"⚠️ 检查失败: {str(e)}"

    def verify(
        self,
        url: str,
        tavily_snippet: str,
        claim: str,
        time_info: str,
    ) -> Dict[str, any]:
        """执行完整的深度验证流程

        这是主入口函数，执行完整的验证流程。

        Args:
            url: 待验证的 URL
            tavily_snippet: Tavily 搜索返回的摘要
            claim: 原始声明

        Returns:
            验证报告字典，包含:
            - url: 验证的 URL
            - scraped_data: 抓取的完整数据
            - credibility_analysis: 可信度分析
            - consistency_check: 一致性检查
            - status: 验证状态 (success/partial/failed)
        """
        logger.info(f"开始深度验证: {url}")

        report = {
            "url": url,
            "scraped_data": None,
            "credibility_analysis": None,
            "consistency_check": None,
            "status": "failed",
        }

        try:
            # 1. 抓取完整网页
            scraped_data = self.scraper.execute(url)
            report["scraped_data"] = scraped_data

            # 2. 分析可信度
            credibility = self.analyze_credibility(
                source=scraped_data.get("source"),
                publish_time=scraped_data.get("publish_time"),
                title=scraped_data.get("title"),
                claim=claim,
                time_info=time_info,
            )
            report["credibility_analysis"] = credibility

            # 3. 一致性检查
            consistency = self.compare_snippet_vs_full(
                tavily_snippet=tavily_snippet,
                full_content=scraped_data.get("content"),
                claim=claim,
                time_info=time_info,
            )
            report["consistency_check"] = consistency

            # 4. 判断验证状态
            if scraped_data.get("content"):
                report["status"] = "success"
            else:
                report["status"] = "partial"  # 抓取成功但正文提取失败

            logger.info(f"深度验证完成: {url} (状态: {report['status']})")
            return report

        except Exception as e:
            logger.error(f"深度验证失败: {url}, 错误: {str(e)}")
            report["status"] = "failed"
            report["error"] = str(e)
            return report

    def format_report(self, report: Dict[str, any]) -> str:
        """格式化验证报告为可读文本

        Args:
            report: verify() 返回的验证报告

        Returns:
            格式化的报告文本
        """
        if report["status"] == "failed":
            return f"""
🚨 **深度验证失败**

URL: {report['url']}
错误: {report.get('error', '未知错误')}
"""

        scraped = report["scraped_data"]
        formatted = f"""
🔬 **深度验证报告**

**验证 URL**: {report['url']}

---

**📄 网页信息**:
- 标题: {scraped.get('title') or '未提取'}
- 来源: {scraped.get('source') or '未提取'}
- 发布时间: {scraped.get('publish_time') or '未提取'}
- 正文长度: {len(scraped.get('content') or '') if scraped.get('content') else 0} 字符

---

**🔍 可信度分析**:
{report['credibility_analysis']}

---

**✅ 一致性检查**:
{report['consistency_check']}

---

**状态**: {'✅ 验证成功' if report['status'] == 'success' else '⚠️ 部分成功（正文提取失败）'}
"""
        return formatted
