"""LangGraph 主图定义

定义聊天机器人的状态图和执行流程。
"""

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from agent.config import config
from agent.logger import setup_logger
from agent.state import State
from agent.tools import TavilyWebSearchTool

# 配置日志
logger = setup_logger(__name__, level=config.log_level)


class ChatbotGraph:
    """聊天机器人图构建器

    封装 LangGraph 状态图的构建逻辑。
    """

    def __init__(self):
        """初始化图构建器"""
        # 验证配置
        config.validate()

        # 初始化 LLM
        self.llm = ChatOpenAI(
            model=config.llm.model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
        )
        logger.info(f"LLM 已初始化: {config.llm.model}")

        # 初始化工具
        self.tools = self._setup_tools()
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        logger.info(f"已绑定 {len(self.tools)} 个工具")

        # 构建图
        self.graph = self._build_graph()
        logger.info("状态图构建完成")

    def _setup_tools(self) -> list:
        """设置工具

        Returns:
            工具列表
        """
        tools = []

        # 添加 Tavily 搜索工具
        try:
            tavily_tool = TavilyWebSearchTool()
            tools.append(tavily_tool.get_langchain_tool())
            logger.info(f"已加载工具: {tavily_tool.name}")
        except Exception as e:
            logger.error(f"加载 Tavily 工具失败: {str(e)}")
            raise

        return tools

    def _build_graph(self) -> StateGraph:
        """构建状态图

        Returns:
            编译后的状态图
        """
        # 创建图构建器
        graph_builder = StateGraph(State)

        # 定义聊天机器人节点
        def chatbot_node(state: State):
            """聊天机器人节点

            Args:
                state: 当前状态

            Returns:
                更新后的状态
            """
            logger.debug(f"处理消息: {len(state['messages'])} 条")
            response = self.llm_with_tools.invoke(state["messages"])
            return {"messages": [response]}

        # 创建工具节点
        tool_node = ToolNode(tools=self.tools)

        # 添加节点
        graph_builder.add_node("chatbot", chatbot_node)
        graph_builder.add_node("tools", tool_node)

        # 添加边
        graph_builder.add_edge(START, "chatbot")
        graph_builder.add_edge("tools", "chatbot")

        # 添加条件边：根据 LLM 响应决定是否调用工具
        graph_builder.add_conditional_edges("chatbot", tools_condition)

        # 添加检查点记忆，实现多轮对话。本改动基于内存存储，后续再改动为sqlite与postgreSQL
        memory = MemorySaver()

        # 编译图(带记忆)
        return graph_builder.compile(checkpointer=memory)

    def get_graph(self):
        """获取编译后的图

        Returns:
            编译后的状态图
        """
        return self.graph


# 创建全局图实例
_chatbot_graph = ChatbotGraph()
graph = _chatbot_graph.get_graph()
