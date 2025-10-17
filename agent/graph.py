"""LangGraph 主图定义

定义事实核查 Agent 的状态图和执行流程。
"""

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agent.config import config
from agent.logger import setup_logger
from agent.state import State
from agent.nodes import (
    call_search_node,
    tools_node,
    update_evidence_node,
    agent_analyze_node,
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

        基于 WebSearch 的完整工具调用流程:
        START → call_search (强制搜索)
                ↓
                生成 AIMessage(tool_calls=[...])
                ↓
                tools (ToolNode 执行搜索)
                ↓
                返回 ToolMessage(搜索结果)
                ↓
                update_evidence (更新 evidence_list)
                ↓
                agent_analyze (LLM 分析搜索结果)
                ↓
                review (用户评估)
                ↓
                ├─ 继续搜索 → call_search (循环)
                ├─ 深度验证 → deep_verify → call_search
                └─ 生成结论 → generate_verdict → END

        Returns:
            编译后的状态图
        """
        # 创建图构建器
        graph_builder = StateGraph(State)

        # 添加节点
        graph_builder.add_node("call_search", call_search_node)
        graph_builder.add_node("tools", tools_node)
        graph_builder.add_node("update_evidence", update_evidence_node)
        graph_builder.add_node("agent_analyze", agent_analyze_node)
        graph_builder.add_node("review", review_evidence_node)
        graph_builder.add_node("deep_verify", deep_verify_node)
        graph_builder.add_node("generate_verdict", generate_verdict_node)

        # 添加边
        graph_builder.add_edge(START, "call_search")

        # call_search → tools (生成 tool_calls)
        graph_builder.add_edge("call_search", "tools")

        # tools → update_evidence (ToolMessage)
        graph_builder.add_edge("tools", "update_evidence")

        # update_evidence → agent_analyze (分析结果)
        graph_builder.add_edge("update_evidence", "agent_analyze")

        # agent_analyze → review (用户评估)
        graph_builder.add_edge("agent_analyze", "review")

        # review 通过 Command 动态路由:
        # → call_search (继续搜索)
        # → deep_verify (深度验证)
        # → generate_verdict (生成结论)

        # deep_verify → call_search (验证后继续搜索)
        graph_builder.add_edge("deep_verify", "call_search")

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

        logger.info("图编译完成，支持基于 WebSearch 的完整工具调用流程")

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
