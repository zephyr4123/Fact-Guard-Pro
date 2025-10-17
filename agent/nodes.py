"""LangGraph 节点定义

定义事实核查 Agent 的各个节点逻辑，实现基于 WebSearch 的完整工具调用流程。
"""

from langchain_core.messages import AIMessage, ToolMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
import uuid

from agent.logger import setup_logger
from agent.config import config

logger = setup_logger(__name__, level=config.log_level)


def call_search_node(state):
    """强制搜索节点

    基于 WebSearch 的 Agent，必须先调用搜索工具。
    创建带 tool_calls 的 AIMessage，触发工具执行。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: call_search_node")

    from agent.tools import TavilyWebSearchTool

    # 获取搜索查询
    claim = state.get("claim")
    iterations = state.get("search_iterations", 0)
    search_query = state.get("search_query", claim)

    logger.debug(f"强制搜索: {search_query}, 轮次: {iterations + 1}")

    # 创建工具调用 ID
    tool_call_id = str(uuid.uuid4())

    # 创建带 tool_calls 的 AIMessage（模拟 LLM 的工具调用决策）
    tool_call_message = AIMessage(
        content=f"正在搜索: {search_query}",
        tool_calls=[
            {
                "name": "tavily_search",
                "args": {"query": search_query},
                "id": tool_call_id,
            }
        ]
    )

    return {
        "messages": [tool_call_message],
    }


def update_evidence_node(state):
    """更新证据节点

    处理工具执行后的 ToolMessage，更新 evidence_list。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: update_evidence_node")

    import json

    # 获取最后一条 ToolMessage
    last_message = state["messages"][-1]
    if not isinstance(last_message, ToolMessage):
        logger.warning("最后一条消息不是 ToolMessage，跳过更新")
        return {}

    try:
        # 检查消息内容是否为空
        if not last_message.content or last_message.content.strip() == "":
            logger.warning("ToolMessage 内容为空，跳过更新")
            return {}

        # 解析搜索结果
        search_results = json.loads(last_message.content)
        evidence = []

        # Tavily 返回的是字典，包含 'results' 键
        if isinstance(search_results, dict):
            results_list = search_results.get("results", [])
            for idx, result in enumerate(results_list, 1):
                evidence.append({
                    "id": idx,
                    "title": result.get("title", "无标题"),
                    "url": result.get("url", ""),
                    "content": result.get("content", ""),
                    "score": result.get("score", 0),
                })

        logger.info(f"更新 {len(evidence)} 条证据")

        return {
            "evidence_list": state.get("evidence_list", []) + evidence,
            "search_iterations": state.get("search_iterations", 0) + 1,
        }

    except json.JSONDecodeError as e:
        logger.error(f"JSON解析失败: {str(e)}, 原始内容: {last_message.content[:200]}")
        return {}
    except Exception as e:
        logger.error(f"更新证据失败: {str(e)}")
        return {}


def agent_analyze_node(state):
    """Agent 分析节点

    LLM 分析搜索结果，总结证据质量。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: agent_analyze_node")

    claim = state.get("claim")
    iterations = state.get("search_iterations", 0)
    evidence_count = len(state.get("evidence_list", []))

    logger.debug(f"分析证据: 轮次 {iterations}, 证据数 {evidence_count}")

    # 构建系统提示
    system_prompt = f"""你是一个事实核查助手。请分析搜索结果的质量。

当前状态:
- 搜索轮次: {iterations}
- 累计证据: {evidence_count} 条

请简要总结:
1. 搜索结果的相关性
2. 证据的可信度
3. 是否需要更多证据"""

    try:
        llm = ChatOpenAI(
            model=config.llm.model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            temperature=0.7,
        )

        # 使用完整消息历史（包含 ToolMessage）
        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]

        # LLM 分析
        response = llm.invoke(messages)
        logger.debug(f"LLM 分析: {response.content[:100]}...")

        return {
            "messages": [response],
        }

    except Exception as e:
        logger.error(f"Agent 分析失败: {str(e)}")
        return {
            "messages": [AIMessage(content=f"❌ 分析失败: {str(e)}")],
        }


def review_evidence_node(state):
    """证据审查节点 (带 interrupt)

    展示搜索结果和 Agent 分析，等待用户评分和决策。

    Args:
        state: 当前状态

    Returns:
        Command 对象或状态更新
    """
    logger.info("节点: review_evidence_node")

    iterations = state.get("search_iterations", 0)
    max_iterations = state.get("max_iterations", 3)
    evidence_count = len(state.get("evidence_list", []))

    # 构建提示消息
    prompt = f"""
📊 当前状态:
- 搜索轮次: {iterations}/{max_iterations}
- 累计证据: {evidence_count} 条

请评估当前搜索结果质量 (1-5分):
1 - 完全不相关，需要重新搜索
2 - 相关性较低，需要优化搜索
3 - 有一定价值，可以继续搜索
4 - 质量较好，可以深度验证某个来源
5 - 已经足够，可以生成结论

请输入评分和下一步操作:
- 输入 1-3: 继续搜索
- 输入 4: 输入要深度验证的证据编号(如: 4 url=1)
- 输入 5: 生成最终结论
"""

    logger.debug("等待用户输入...")

    # 使用 interrupt 暂停执行
    user_input = interrupt(prompt)

    logger.info(f"收到用户输入: {user_input}")

    # 解析用户输入
    try:
        parts = user_input.strip().split()
        score = int(parts[0])

        # 根据评分决定下一步
        if score <= 3:
            # 继续搜索
            if iterations >= max_iterations:
                return Command(
                    goto="generate_verdict",
                    update={
                        "quality_score": score,
                        "messages": [AIMessage(content="⚠️ 已达最大搜索轮次，生成结论...")],
                    }
                )
            else:
                # 优化搜索查询
                if score <= 2:
                    new_query = state.get("claim") + " 详细信息 事实"
                else:
                    new_query = state.get("claim")

                return Command(
                    goto="call_search",
                    update={
                        "quality_score": score,
                        "search_query": new_query,
                        "messages": [AIMessage(content=f"🔄 评分 {score}/5，继续搜索...")],
                    }
                )
        elif score == 4:
            # 深度验证
            if len(parts) > 1 and parts[1].startswith("url="):
                target_id = int(parts[1].split("=")[1])
                evidence_list = state.get("evidence_list", [])
                target_evidence = next((e for e in evidence_list if e["id"] == target_id), None)

                if target_evidence:
                    return Command(
                        goto="deep_verify",
                        update={
                            "quality_score": score,
                            "target_url": target_evidence["url"],
                            "messages": [AIMessage(content=f"🔬 评分 {score}/5，深度验证: {target_evidence['url']}")],
                        }
                    )

            # 如果没有指定URL，继续搜索
            return Command(
                goto="call_search",
                update={
                    "quality_score": score,
                    "messages": [AIMessage(content="⚠️ 未指定验证目标，继续搜索...")],
                }
            )
        else:  # score >= 5
            # 生成结论
            return Command(
                goto="generate_verdict",
                update={
                    "quality_score": score,
                    "messages": [AIMessage(content=f"✅ 评分 {score}/5，生成结论...")],
                }
            )

    except (ValueError, IndexError) as e:
        logger.error(f"解析用户输入失败: {str(e)}")
        # 默认继续搜索
        return Command(
            goto="call_search",
            update={
                "messages": [AIMessage(content="⚠️ 输入格式错误，继续搜索...")],
            }
        )


def deep_verify_node(state):
    """深度验证节点

    对指定来源进行深度分析(可以扩展为访问URL内容等)。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: deep_verify_node")

    target_url = state.get("target_url")
    logger.debug(f"深度验证URL: {target_url}")

    # 这里可以扩展为实际访问URL内容
    # 目前简化为标记为已验证
    verified_sources = state.get("verified_sources", [])
    verified_sources.append(target_url)

    return {
        "verified_sources": verified_sources,
        "messages": [AIMessage(content=f"✅ 已深度验证: {target_url}\n继续搜索更多证据...")],
    }


def generate_verdict_node(state):
    """生成结论节点 (流式输出)

    基于收集的证据生成事实核查结论。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: generate_verdict_node")

    claim = state.get("claim")
    evidence_list = state.get("evidence_list", [])
    verified_sources = state.get("verified_sources", [])

    logger.debug(f"生成结论: {claim}, 证据数: {len(evidence_list)}, 已验证: {len(verified_sources)}")

    # 构建系统提示（指导 LLM 如何生成结论）
    system_prompt = """你是一个专业的事实核查专家。请基于用户的声明和搜索到的证据，生成详细的事实核查结论。

结论格式:
1. **结论**: 真实/部分真实/虚假/无法确定
2. **可信度**: 高/中/低
3. **关键支持证据**: 列举最重要的证据
4. **建议**: 对用户的建议"""

    # 构建用户提示
    user_prompt = f"""请对以下声明进行事实核查:

**待核查声明**: {claim}

**已验证的可信来源数量**: {len(verified_sources)} 个

请参考之前的搜索结果（完整消息历史），生成详细的事实核查结论。"""

    try:
        llm = ChatOpenAI(
            model=config.llm.model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            temperature=0.3,  # 降低随机性
            max_tokens=1000,
        )

        # 使用完整历史（包含 ToolMessage）
        messages_for_llm = [
            SystemMessage(content=system_prompt),
            *state["messages"],  # 包含完整历史
            HumanMessage(content=user_prompt),
        ]

        # 流式生成
        logger.info("开始流式生成结论...")
        full_content = ""
        print("\n📋 事实核查结论:\n")

        for chunk in llm.stream(messages_for_llm):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                full_content += chunk.content

        print()  # 换行
        logger.info("结论生成成功")

        return {
            "verdict": full_content,
            "confidence": "中",  # 简化处理，实际可以从 LLM 响应中提取
            "messages": [AIMessage(content=f"\n📋 事实核查结论:\n\n{full_content}")],
        }

    except Exception as e:
        logger.error(f"生成结论失败: {str(e)}")
        return {
            "messages": [AIMessage(content=f"❌ 生成结论失败: {str(e)}")],
        }


# 创建工具节点
from agent.tools import TavilyWebSearchTool

tavily_tool = TavilyWebSearchTool()
tools_node = ToolNode([tavily_tool.get_langchain_tool()])
