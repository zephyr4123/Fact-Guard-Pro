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
            time_info: 时间工具返回的时间信息

        Returns:
            系统提示词字符串
        """
        return f"""你是一个事实核查助手。用户需要核查以下声明:

"{claim}"

你可以使用以下工具:
1. tavily_search: 搜索网络信息
2. get_current_time: 获取当前时间

当前搜索轮次: {iterations + 1}/{max_iterations}
允许搜索: {'是' if allow_search else '否'}
时间信息: {time_info if time_info else '无'}

**重要规则**:
1. 如果查询中包含"最近"、"今天"、"昨天"、"这周"、"本月"等时间关键词:
   - 如果没有时间信息（时间信息=无），先调用 get_current_time 获取当前时间
   - 如果已有时间信息（时间信息不为空），则跳过 get_current_time

2. 当调用 tavily_search 时:
   - 如果 时间信息 不为空，**必须**将时间信息直接插入到搜索查询字符串中
   - 例如: 如果 claim="nvidia今天是不是有什么大事", 时间信息="当前时间: 2025-10-17 (星期四)"
   - 则搜索查询应为: "nvidia 2025-10-17 大事"
   - **绝对不要**使用 start_date 或 end_date 参数，只能在 query 字符串中包含时间

3. **搜索控制**:
   - 如果 允许搜索=是，可以调用 tavily_search 进行搜索
   - 如果 允许搜索=否，不要调用任何工具，直接结束

4. 每轮只能搜索一次

无论是否存在时间信息，当 允许搜索=是 时都需要调用 tavily_search 工具进行联网搜索，因为你的定位是网络信息收集者。除非回答的问题是完全基于历史对话的，例如：总结我刚才说的话、我刚才问什么类似的，才不用搜索。不然都要搜索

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
    def build_user_prompt(claim: str, verified_count: int) -> str:
        """构建生成结论的用户提示

        Args:
            claim: 待核查的声明
            verified_count: 已验证来源数量

        Returns:
            提示词字符串
        """
        return f"""请对以下声明进行事实核查:

**待核查声明**: {claim}

**已验证的可信来源数量**: {verified_count} 个

请参考之前的搜索结果（完整消息历史），生成详细的事实核查结论。

**注意：**

不一定是权威媒体（如新华网、各大高校）的来源信息来源才是正确的，如果返回的结果中有多个媒体都认为是对的、或者有这个消息，那就可以认为是对的。尽信某些特定的不如不要信，牢记这个原则

"""
