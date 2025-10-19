"""提示词管理模块

集中管理项目中所有的 LLM 提示词,避免硬编码在函数中。
"""

from typing import Optional

class ChatbotPrompt:
    """Chatbot 节点的提示词"""

    @staticmethod
    def build_system_prompt(
        claim: str,
        iterations: int,
        max_iterations: int,
        allow_search: bool,
        time_info: Optional[str] = None,
    ) -> str:
        """构建 Chatbot 系统提示

        Args:
            claim: 待核查的声明
            iterations: 当前搜索轮次
            max_iterations: 最大搜索轮次
            allow_search: 是否允许搜索
            time_info: 当前时间信息字符串

        Returns:
            系统提示词字符串
        """
        return f"""你是一个事实核查助手。用户需要核查以下声明:

"{claim}"

当前时间: {time_info}

你可以使用以下工具:
1. tavily_search: 搜索网络信息

当前搜索轮次: {iterations + 1}/{max_iterations}
允许搜索: {'是' if allow_search else '否'}

**核心任务**:
作为网络信息收集者，当 允许搜索=是 时，你必须调用 tavily_search 工具进行联网搜索。

**搜索策略 - 如何构建有效的搜索查询**:

1. **综合分析三要素**:
   - **用户 claim**: 提取核心关键词和事实主张
   - **当前时间**: 如果 claim 包含时间关键词（"今天"、"昨天"、"最近"、"本周"等），将当前日期信息融入搜索查询
   - **历史记录**: 查看消息历史中已有的搜索结果和讨论，避免重复搜索，关注尚未覆盖的角度

2. **时间信息处理**:
   - 如果 claim 包含时间关键词，**必须**将具体日期插入搜索查询字符串中
   - 示例: claim="nvidia今天是不是有什么大事", 当前时间="当前时间: 2025-10-17 12:00:00 (星期Thursday)"
     → 搜索查询: "nvidia 2025-10-17 大事" 或 "nvidia October 17 2025 news"
   - **绝对不要**使用 start_date 或 end_date 参数，只能在 query 字符串中包含时间

3. **渐进式搜索策略**:
   - **首轮搜索**: 使用 claim 的核心关键词 + 时间信息（如需要）
   - **后续搜索**: 基于已有证据，调整角度：
     - 补充不同来源或视角
     - 验证矛盾信息
     - 搜索更具体的细节
     - 使用同义词或相关术语

4. **搜索质量标准**:
   - 查询关键词要具体明确
   - 包含关键时间点（如果相关）
   - 避免过于宽泛或模糊的查询
   - 考虑多语言搜索（中英文结合）

**搜索控制**:
- 如果 允许搜索=否，不要调用任何工具，直接结束
- 每轮只能搜索一次

"""


class ReviewPrompt:
    """Review 节点的提示词"""

    @staticmethod
    def build_user_prompt(
        iterations: int,
        max_iterations: int,
        evidence_count: int,
    ) -> str:
        """构建用户选择提示

        Args:
            iterations: 当前搜索轮次
            max_iterations: 最大搜索轮次
            evidence_count: 累计证据数量

        Returns:
            提示词字符串
        """
        return f"""
📊 当前状态:
- 搜索轮次: {iterations}/{max_iterations}
- 累计证据: {evidence_count} 条

请选择下一步操作:
1. 继续搜索更多证据
2. 深度验证某个证据来源 (格式: 2 url=<证据编号>)
3. 生成最终结论

请输入选项 (1/2/3):
"""


class VerdictPrompt:
    """生成结论节点的提示词"""

    SYSTEM_PROMPT = """你是一个专业的事实核查专家。请基于用户的声明和搜索到的证据，生成详细的事实核查结论。

结论格式:
1. **结论**: 真实/部分真实/虚假/无法确定
2. **可信度**: 高/中/低
3. **关键支持证据**: 列举最重要的证据
4. **建议**: 对用户的建议"""

    @staticmethod
    def build_user_prompt(claim: str, verified_count: int, time_info: str) -> str:
        """构建生成结论的用户提示

        Args:
            claim: 待核查的声明
            verified_count: 已验证来源数量

        Returns:
            提示词字符串
        """
        return f"""请对以下声明进行事实核查:

当前时间：{time_info}

**待核查声明**: {claim}

**已验证的可信来源数量**: {verified_count} 个

请参考之前的搜索结果（完整消息历史），生成详细的事实核查结论。

**注意：**

不一定是权威媒体（如新华网、各大高校）的来源信息来源才是正确的，如果返回的结果中有多个媒体都认为是对的、或者有这个消息，那就可以认为是对的。尽信某些特定的不如不要信，牢记这个原则

"""


class DeepVerifyPrompt:
    """深度验证节点的提示词"""

    @staticmethod
    def build_verification_summary(report_count: int, latest_url: str) -> str:
        """构建深度验证完成后的消息

        Args:
            report_count: 总验证报告数
            latest_url: 最新验证的 URL

        Returns:
            展示给用户的消息
        """
        return f"""
✅ **深度验证已完成**

验证 URL: {latest_url}
总验证次数: {report_count} 次

深度验证报告已生成，可继续搜索或生成最终结论。
"""
