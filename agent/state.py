from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    """事实核查 Agent 状态"""
    messages: Annotated[list, add_messages]

    # 核查主题
    claim: Optional[str]  # 待核查的声明/问题

    # 搜索控制
    search_query: Optional[str]  # 当前搜索查询
    search_iterations: int  # 搜索轮数
    max_iterations: int  # 最大搜索轮数
    allow_search: bool  # 是否允许进行搜索（True=允许，False=已完成本轮搜索）

    # 证据收集
    evidence_list: list  # 所有搜索到的证据
    quality_score: Optional[int]  # 用户对当前搜索结果的评分(1-5)

    # 深度验证
    target_url: Optional[str]  # 需要深度验证的URL
    verified_sources: list  # 已验证的可信来源
    verification_reports: list  # 深度验证报告列表

    # 最终结论
    verdict: Optional[str]  # 事实核查结论

    # 用户反馈
    user_action: Optional[str]  # 用户下一步操作(continue_search/deep_verify/generate_verdict/end)

    # 当前对话轮次
    conversation_round: int=1
