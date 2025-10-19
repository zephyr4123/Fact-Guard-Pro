"""LangGraph 主图定义

定义事实核查 Agent 的状态图和执行流程。
"""

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agent.config import config
from agent.logger import setup_logger
from agent.state import State
from agent.nodes import (
    chatbot_node,
    tools_node,
    tools_condition,
    update_evidence_node,
    review_evidence_node,
    deep_verify_node,
    generate_verdict_node,
)

# 配置日志
logger = setup_logger(__name__, level=config.log_level)


class FactCheckGraph:
    """事实核查图构建器

    封装 LangGraph 状态图的构建逻辑，实现多轮验证搜索流程。
    """

    def __init__(self):
        """初始化图构建器"""
        # 验证配置
        config.validate()
        logger.info("配置验证通过")

        # 构建图
        self.graph = self._build_graph()
        logger.info("事实核查状态图构建完成")

    def _build_graph(self) -> StateGraph:
        """构建状态图

        新的工具调用流程（基于 LLM 自动判断）:
        START → chatbot (LLM 自动判断是否调用工具)
                ↓
                条件边 (tools_condition)
                ↓
                ├─ 有 tool_calls → tools (执行工具)
                │                   ↓
                │                   chatbot (获取工具结果并继续)
                │                   ↓
                │                   条件边 (循环直到没有 tool_calls)
                │
                └─ 无 tool_calls → update_evidence (更新证据)
                                    ↓
                                    review (用户评估)
                                    ↓
                                    ├─ 继续搜索 → chatbot (循环)
                                    ├─ 深度验证 → deep_verify → update_evidence → review (回到用户决策)
                                    └─ 生成结论 → generate_verdict → END

        Returns:
            编译后的状态图
        """
        # 创建图构建器
        graph_builder = StateGraph(State)

        # 添加节点
        graph_builder.add_node("chatbot", chatbot_node)
        graph_builder.add_node("tools", tools_node)
        graph_builder.add_node("update_evidence", update_evidence_node)
        graph_builder.add_node("review", review_evidence_node)
        graph_builder.add_node("deep_verify", deep_verify_node)
        graph_builder.add_node("generate_verdict", generate_verdict_node)

        # 添加边
        # START → chatbot
        graph_builder.add_edge(START, "chatbot")

        # chatbot → 条件边（判断是否有工具调用）
        graph_builder.add_conditional_edges(
            "chatbot",
            tools_condition,
            {
                "tools": "tools",  # 有工具调用，执行工具
                "update_evidence": "update_evidence",  # 无工具调用，更新证据
            }
        )

        # tools → chatbot（工具执行后返回 chatbot）
        graph_builder.add_edge("tools", "chatbot")

        # update_evidence → review
        graph_builder.add_edge("update_evidence", "review")

        # review 通过 Command 动态路由:
        # → chatbot (继续搜索)
        # → deep_verify (深度验证)
        # → generate_verdict (生成结论)

        # deep_verify → update_evidence → review (验证后回到用户决策)
        graph_builder.add_edge("deep_verify", "update_evidence")

        # generate_verdict → END
        graph_builder.add_edge("generate_verdict", END)

        # 添加检查点记忆
        memory = MemorySaver()

        # 编译图(带记忆和 interrupt 支持)
        compiled_graph = graph_builder.compile(
            checkpointer=memory,
            interrupt_before=[],  # 不在节点前 interrupt
            interrupt_after=[],   # 不在节点后 interrupt，由节点内部控制
        )

        logger.info("图编译完成，支持基于 LLM 自动判断的工具调用流程")

        return compiled_graph

    def get_graph(self):
        """获取编译后的图

        Returns:
            编译后的状态图
        """
        return self.graph


# 创建全局图实例
_fact_check_graph = FactCheckGraph()
graph = _fact_check_graph.get_graph()
