"""LangGraph 主图定义

定义事实核查 Agent 的状态图和执行流程。
"""

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agent.config import config
from agent.logger import setup_logger
from agent.state import State
from agent.nodes import (
    extract_claim_node,
    search_evidence_node,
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

        流程:
        START → extract_claim → search_evidence → review_evidence (interrupt)
                ↓ (根据用户反馈)
                ├─ continue_search → search_evidence (评分1-3)
                ├─ deep_verify → search_evidence (评分4)
                └─ generate_verdict → END (评分5)

        Returns:
            编译后的状态图
        """
        # 创建图构建器
        graph_builder = StateGraph(State)

        # 添加节点
        graph_builder.add_node("extract_claim", extract_claim_node)
        graph_builder.add_node("search_evidence", search_evidence_node)
        graph_builder.add_node("review_evidence", review_evidence_node)
        graph_builder.add_node("deep_verify", deep_verify_node)
        graph_builder.add_node("generate_verdict", generate_verdict_node)

        # 添加边
        graph_builder.add_edge(START, "extract_claim")
        graph_builder.add_edge("extract_claim", "search_evidence")
        graph_builder.add_edge("search_evidence", "review_evidence")

        # review_evidence 通过 Command 动态路由，不需要显式添加边
        # 可能的路由: → search_evidence, → deep_verify, → generate_verdict

        # deep_verify 后继续搜索
        graph_builder.add_edge("deep_verify", "search_evidence")

        # generate_verdict 后结束
        graph_builder.add_edge("generate_verdict", END)

        # 添加检查点记忆
        memory = MemorySaver()

        # 编译图(带记忆和 interrupt 支持)
        compiled_graph = graph_builder.compile(
            checkpointer=memory,
            interrupt_before=[],  # 不在节点前 interrupt
            interrupt_after=[],   # 不在节点后 interrupt，由节点内部控制
        )

        logger.info("图编译完成，支持 interrupt 和 Command")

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
