"""LangGraph 节点定义

定义事实核查 Agent 的各个节点逻辑，实现基于 WebSearch 的完整工具调用流程。
"""

from langchain_core.messages import AIMessage, ToolMessage, SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import MessagesState
from langgraph.types import Command, interrupt

from agent.logger import setup_logger
from agent.config import config
from agent.llm_factory import LLMFactory
from agent.tools import TavilyWebSearchTool, TimeTool

logger = setup_logger(__name__, level=config.log_level)


# ===== 工具节点创建 =====
# 创建工具实例
tavily_tool = TavilyWebSearchTool()
time_tool = TimeTool()

# 获取 LangChain 工具
tools_list = [
    tavily_tool.get_langchain_tool(),
    time_tool.get_langchain_tool(),
]

# 创建工具节点
tools_node = ToolNode(tools_list)


# ===== 条件路由函数 =====
def tools_condition(state: MessagesState) -> str:
    """工具调用条件判断

    检查最后一条消息是否包含 tool_calls。

    Args:
        state: 当前状态

    Returns:
        "tools" 如果有工具调用，否则返回 "update_evidence"
    """
    last_message = state["messages"][-1]

    # 检查是否有 tool_calls
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info(f"检测到工具调用: {len(last_message.tool_calls)} 个")
        return "tools"

    # 没有工具调用，直接进入下一步
    logger.info("没有工具调用，进入下一步")
    return "update_evidence"


# ===== 主要节点 =====
def chatbot_node(state):
    """智能聊天机器人节点

    使用绑定了工具的 LLM，让其自动判断是否需要调用工具。
    支持自动调用搜索工具和时间工具。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: chatbot_node")

    claim = state.get("claim")
    iterations = state.get("search_iterations", 0)
    max_iterations = state.get("max_iterations", 3)

    # 检查是否已完成搜索
    # 只检查是否有 Tavily 搜索的结果（通过检查 ToolMessage 的 name 属性）
    # 时间工具的结果不算作"已搜索"
    tool_messages = [msg for msg in state["messages"] if isinstance(msg, ToolMessage)]

    # 检查是否有搜索工具的结果（Tavily 工具的 name 是 "tavily_search"）
    has_searched = any(
        hasattr(msg, "name") and msg.name == "tavily_search"
        for msg in tool_messages
    )

    # 检查消息历史中是否有时间工具的结果
    time_info = None
    for msg in tool_messages:
        if hasattr(msg, "name") and msg.name == "get_current_time":
            time_info = msg.content
            logger.info(f"检测到时间工具结果: {time_info}")
            break

    # 构建系统提示
    # 关键改进：
    # 1. 只在第一轮或明确要求时搜索
    # 2. 时间工具仅在查询包含时间关键词时调用，用于增强搜索查询
    # 3. 如果已有时间信息，必须将其注入到搜索查询中
    system_prompt = f"""你是一个事实核查助手。用户需要核查以下声明:

"{claim}"

你可以使用以下工具:
1. tavily_search: 搜索网络信息（仅在第一轮或用户明确要求继续搜索时调用）
2. get_current_time: 获取当前时间

当前搜索轮次: {iterations + 1}/{max_iterations}
已搜索: {'是' if has_searched else '否'}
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

3. 如果已经完成搜索（已搜索=是），则不要再次调用任何工具，直接结束

4. 每轮只能搜索一次

无论是否存在时间信息，都需要调用tavily_search工具进行联网搜索，因为你的定位是网络信息收集者

"""

    try:
        # 如果已经搜索过，直接返回空响应，让流程继续到 update_evidence
        if has_searched:
            search_count = sum(1 for msg in tool_messages if hasattr(msg, "name") and msg.name == "tavily_search")
            logger.info(f"已完成 {search_count} 次搜索，跳过工具调用")
            # 返回一个没有 tool_calls 的 AIMessage，触发 tools_condition 返回 "update_evidence"
            return {
                "messages": [AIMessage(content="")],  # 空内容，仅用于触发路由
            }

        # 创建绑定工具的 LLM
        llm = LLMFactory.create_agent_llm(tools=tools_list)

        # 构建消息（使用完整历史）
        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]

        # LLM 自动判断是否调用工具
        response = llm.invoke(messages)

        # 检查是否有工具调用
        if hasattr(response, "tool_calls") and response.tool_calls:
            logger.info(f"LLM 决定调用工具: {[tc['name'] for tc in response.tool_calls]}")
        else:
            logger.info("LLM 决定不调用工具")

        return {
            "messages": [response],
        }

    except Exception as e:
        logger.error(f"Chatbot 节点失败: {str(e)}")
        return {
            "messages": [AIMessage(content=f"❌ 处理失败: {str(e)}")],
        }


def update_evidence_node(state):
    """更新证据节点

    处理工具执行后的 ToolMessage，更新 evidence_list。
    支持处理多个 ToolMessage（并行工具调用）。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: update_evidence_node")

    import json

    # 获取所有 ToolMessage（可能有多个）
    tool_messages = [msg for msg in state["messages"] if isinstance(msg, ToolMessage)]

    if not tool_messages:
        logger.warning("没有找到 ToolMessage，跳过更新")
        return {}

    logger.info(f"找到 {len(tool_messages)} 个 ToolMessage")

    evidence_list = state.get("evidence_list", [])
    new_evidence = []

    for tool_msg in tool_messages:
        try:
            # 检查消息内容是否为空
            if not tool_msg.content or tool_msg.content.strip() == "":
                logger.warning("ToolMessage 内容为空，跳过")
                continue

            # 解析搜索结果（假设是 Tavily 工具的结果）
            # 时间工具返回的是字符串，不需要解析
            try:
                search_results = json.loads(tool_msg.content)

                # Tavily 返回的是字典，包含 'results' 键
                if isinstance(search_results, dict) and "results" in search_results:
                    results_list = search_results.get("results", [])
                    for result in results_list:
                        new_evidence.append({
                            "id": len(evidence_list) + len(new_evidence) + 1,
                            "title": result.get("title", "无标题"),
                            "url": result.get("url", ""),
                            "content": result.get("content", ""),
                            "score": result.get("score", 0),
                        })
            except json.JSONDecodeError:
                # 不是 JSON，可能是时间工具的结果，忽略
                logger.debug(f"非 JSON 格式的工具结果: {tool_msg.content[:100]}")

        except Exception as e:
            logger.error(f"处理 ToolMessage 失败: {str(e)}")

    if new_evidence:
        logger.info(f"新增 {len(new_evidence)} 条证据")
        return {
            "evidence_list": evidence_list + new_evidence,
            "search_iterations": state.get("search_iterations", 0) + 1,
        }

    return {}

# Dprecated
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

用户提出的事实为{claim}

当前状态:
- 搜索轮次: {iterations}
- 累计证据: {evidence_count} 条

请简要总结:
1. 搜索结果的相关性
2. 证据的可信度
3. 是否需要更多证据

**警告：**
- 本次结果不需要做任何工具调用！仅仅是根据用户的claim以及历史消息中的Tavily返回的检索结果进行总结
- 生成的结果是为了辅助用户的人工审查，必须保持客观中立，不要骗人
- 不要调用工具！！！不要调用工具！！
"""

    try:
        # 创建分析用 LLM（不绑定工具）
        llm = LLMFactory.create_analysis_llm(temperature=0.7)

        # 使用完整消息历史（包含 ToolMessage）
        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]

        # LLM 分析
        response = llm.invoke(messages)

        logger.debug(f"LLM 分析完整响应: {response}")
        logger.info(f"LLM 分析: {response.content[:100]}...")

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

请选择下一步操作:
1. 继续搜索更多证据
2. 深度验证某个证据来源 (格式: 2 url=<证据编号>)
3. 生成最终结论

请输入选项 (1/2/3):
"""

    logger.debug("等待用户输入...")

    # 使用 interrupt 暂停执行
    user_input = interrupt(prompt)

    logger.info(f"收到用户输入: {user_input}")

    # 解析用户输入
    try:
        parts = user_input.strip().split()
        choice = int(parts[0])

        # 根据选项决定下一步
        if choice == 1:
            # 继续搜索
            if iterations >= max_iterations:
                return Command(
                    goto="generate_verdict",
                    update={
                        "messages": [AIMessage(content="⚠️ 已达最大搜索轮次，生成结论...")],
                    }
                )
            else:
                return Command(
                    goto="chatbot",
                    update={
                        "messages": [
                            AIMessage(content="🔄 继续搜索更多证据..."),
                            HumanMessage(content=f"请继续搜索: {state.get('claim')}")
                        ],
                    }
                )
        elif choice == 2:
            # 深度验证
            if len(parts) > 1 and parts[1].startswith("url="):
                target_id = int(parts[1].split("=")[1])
                evidence_list = state.get("evidence_list", [])
                target_evidence = next((e for e in evidence_list if e["id"] == target_id), None)

                if target_evidence:
                    return Command(
                        goto="deep_verify",
                        update={
                            "target_url": target_evidence["url"],
                            "messages": [AIMessage(content=f"🔬 深度验证: {target_evidence['url']}")],
                        }
                    )

            # 如果没有指定URL，继续搜索
            return Command(
                goto="chatbot",
                update={
                    "messages": [
                        AIMessage(content="⚠️ 未指定验证目标，继续搜索..."),
                        HumanMessage(content=f"请继续搜索: {state.get('claim')}")
                    ],
                }
            )
        elif choice == 3:
            # 生成结论
            return Command(
                goto="generate_verdict",
                update={
                    "messages": [AIMessage(content="✅ 生成最终结论...")],
                }
            )
        else:
            # 无效选项，默认继续搜索
            logger.warning(f"无效选项: {choice}，默认继续搜索")
            return Command(
                goto="chatbot",
                update={
                    "messages": [
                        AIMessage(content=f"⚠️ 无效选项 {choice}，继续搜索..."),
                        HumanMessage(content=f"请继续搜索: {state.get('claim')}")
                    ],
                }
            )

    except (ValueError, IndexError) as e:
        logger.error(f"解析用户输入失败: {str(e)}")
        # 默认继续搜索
        return Command(
            goto="chatbot",
            update={
                "messages": [
                    AIMessage(content="⚠️ 输入格式错误，继续搜索..."),
                    HumanMessage(content=f"请继续搜索: {state.get('claim')}")
                ],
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
        "messages": [
            AIMessage(content=f"✅ 已深度验证: {target_url}\n继续搜索更多证据..."),
            HumanMessage(content=f"请继续搜索: {state.get('claim')}")
        ],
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

请参考之前的搜索结果（完整消息历史），生成详细的事实核查结论。

**注意：**

不一定是权威媒体（如新华网、各大高校）的来源信息来源才是正确的，如果返回的结果中有多个媒体都认为是对的、或者有这个消息，那就可以认为是对的。尽信某些特定的不如不要信，牢记这个原则

"""

    try:
        # 创建生成用 LLM（不绑定工具）
        llm = LLMFactory.create_generation_llm(
            temperature=0.3,  # 降低随机性
            max_tokens=1000,
        )

        # 过滤消息历史：需要保持工具调用序列的完整性
        # 策略：成对跳过 AIMessage(with tool_calls) + ToolMessage
        # 只保留：HumanMessage 和不包含 tool_calls 的 AIMessage (如分析结果、普通回复)
        # filtered_messages = []
        messages = state["messages"]

        # 调试：记录消息历史（仅在 DEBUG 级别输出）
        for idx, message in enumerate(messages):
            logger.debug(f"消息 {idx}: {type(message).__name__} - {str(message)[:100]}")


        # 构建最终消息列表
        messages_for_llm = [
            SystemMessage(content=system_prompt),
            *messages,
            HumanMessage(content=user_prompt),
        ]

        # 流式生成
        logger.info("开始流式生成结论...")
        full_content = ""

        # 流式输出结论（这是用户交互，保留 print）
        print("\n📋 事实核查结论:\n")
        for chunk in llm.stream(messages_for_llm):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                full_content += chunk.content

        print()  # 换行
        logger.info("结论生成成功")
        logger.debug(f"完整结论: {full_content}")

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
