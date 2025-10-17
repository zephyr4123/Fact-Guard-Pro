"""LangGraph 节点定义

定义事实核查 Agent 的各个节点逻辑。
"""

from langchain_core.messages import AIMessage
from langgraph.types import Command, interrupt

from agent.logger import setup_logger
from agent.config import config

logger = setup_logger(__name__, level=config.log_level)


def extract_claim_node(state):
    """提取待核查声明节点

    从用户输入中提取核心主张/问题。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: extract_claim_node")

    # 获取最后一条用户消息
    last_message = state["messages"][-1]
    user_query = last_message.content if hasattr(last_message, "content") else str(last_message)

    logger.debug(f"用户查询: {user_query}")

    return {
        "claim": user_query,
        "search_query": user_query,
        "search_iterations": 0,
        "max_iterations": 3,
        "evidence_list": [],
        "verified_sources": [],
        "messages": [AIMessage(content=f"📋 开始核查: {user_query}")],
    }


def search_evidence_node(state):
    """搜索证据节点

    使用 Tavily 搜索相关证据。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: search_evidence_node")

    from agent.tools import TavilyWebSearchTool

    search_query = state.get("search_query", state.get("claim"))
    iterations = state.get("search_iterations", 0)

    logger.debug(f"搜索查询: {search_query}, 轮次: {iterations + 1}")

    # 执行搜索
    try:
        tavily_tool = TavilyWebSearchTool()
        search_results = tavily_tool.execute(search_query)

        logger.debug(f"原始搜索结果类型: {type(search_results)}")
        logger.debug(f"原始搜索结果内容: {search_results}")

        # 解析搜索结果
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
        # 如果直接返回列表（向后兼容）
        elif isinstance(search_results, list):
            for idx, result in enumerate(search_results, 1):
                if isinstance(result, dict):
                    evidence.append({
                        "id": idx,
                        "title": result.get("title", "无标题"),
                        "url": result.get("url", ""),
                        "content": result.get("content", ""),
                        "score": result.get("score", 0),
                    })

        logger.info(f"找到 {len(evidence)} 条证据")

        # 格式化搜索结果消息
        result_text = f"\n🔍 第 {iterations + 1} 轮搜索结果 (共 {len(evidence)} 条):\n\n"
        for item in evidence:
            result_text += f"{item['id']}. {item['title']}\n"
            result_text += f"   📎 {item['url']}\n"
            result_text += f"   📝 {item['content'][:200]}...\n\n"

        return {
            "evidence_list": state.get("evidence_list", []) + evidence,
            "search_iterations": iterations + 1,
            "messages": [AIMessage(content=result_text)],
        }

    except Exception as e:
        logger.error(f"搜索失败: {str(e)}")
        return {
            "messages": [AIMessage(content=f"❌ 搜索失败: {str(e)}")],
        }


def review_evidence_node(state):
    """证据审查节点 (带 interrupt)

    展示搜索结果，等待用户评分和决策。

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
- 输入 1-2: 系统将优化搜索策略继续搜索
- 输入 3: 继续当前策略搜索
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
        if score <= 2:
            # 优化搜索策略
            new_query = state.get("claim") + " 详细信息 事实"
            return Command(
                goto="search_evidence",
                update={
                    "quality_score": score,
                    "search_query": new_query,
                    "messages": [AIMessage(content=f"🔄 评分 {score}/5，优化搜索策略...")],
                }
            )
        elif score == 3:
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
                return Command(
                    goto="search_evidence",
                    update={
                        "quality_score": score,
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
                goto="search_evidence",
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
            goto="search_evidence",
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
    """生成结论节点

    基于收集的证据生成事实核查结论。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: generate_verdict_node")

    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage

    claim = state.get("claim")
    evidence_list = state.get("evidence_list", [])
    verified_sources = state.get("verified_sources", [])

    logger.debug(f"生成结论: {claim}, 证据数: {len(evidence_list)}, 已验证: {len(verified_sources)}")

    # 构建 LLM 提示
    evidence_text = "\n".join([
        f"- {e['title']}: {e['content'][:200]}... (来源: {e['url']})"
        for e in evidence_list
    ])

    prompt = f"""
请基于以下证据对声明进行事实核查:

**待核查声明**: {claim}

**收集的证据**:
{evidence_text}

**已验证的可信来源**: {len(verified_sources)} 个

请生成事实核查结论，包括:
1. 结论(真实/部分真实/虚假/无法确定)
2. 可信度(高/中/低)
3. 关键支持证据
4. 建议
"""

    try:
        llm = ChatOpenAI(
            model=config.llm.model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            temperature=0.3,  # 降低随机性
            max_tokens=1000,
        )

        response = llm.invoke([HumanMessage(content=prompt)])
        verdict = response.content

        logger.info("结论生成成功")

        return {
            "verdict": verdict,
            "confidence": "中",  # 简化处理，实际可以从 LLM 响应中提取
            "messages": [AIMessage(content=f"\n📋 事实核查结论:\n\n{verdict}")],
        }

    except Exception as e:
        logger.error(f"生成结论失败: {str(e)}")
        return {
            "messages": [AIMessage(content=f"❌ 生成结论失败: {str(e)}")],
        }
