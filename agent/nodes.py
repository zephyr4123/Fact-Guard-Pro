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
from agent.prompt import ChatbotPrompt, ReviewPrompt, VerdictPrompt, DeepVerifyPrompt
from agent.analyzer import DeepVerifier

logger = setup_logger(__name__, level=config.log_level)


# ===== 工具节点创建 =====
# 创建工具实例
tavily_tool = TavilyWebSearchTool()
time_tool = TimeTool()

# 获取 LangChain 工具
# 注意: time_tool 不再绑定到 LLM,而是在提示词中直接注入时间信息
tools_list = [
    tavily_tool.get_langchain_tool(),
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
    支持自动调用搜索工具。时间信息通过提示词直接注入。

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info(f"当前 messages 数量: {len(state['messages'])}")
    logger.info("节点: chatbot_node")

    claim = state.get("claim")
    iterations = state.get("search_iterations", 0)
    max_iterations = state.get("max_iterations", 3)

    # 使用 allow_search 标记来控制是否允许搜索
    # - 初次进入时，allow_search 默认为 True（允许首次搜索）
    # - 搜索完成后，allow_search 会被设置为 False
    # - 用户选择"继续搜索"或"深度验证"后，allow_search 会被重新设置为 True
    allow_search = state.get("allow_search", True)

    # 直接获取当前时间信息（不再通过工具调用）
    time_info = time_tool.execute()

    

    # 构建系统提示
    system_prompt = ChatbotPrompt.build_system_prompt(
        claim=claim,
        iterations=iterations,
        max_iterations=max_iterations,
        allow_search=allow_search,
        time_info=time_info,
    )

    try:
        # 如果不允许搜索，直接返回空响应，让流程继续到 update_evidence
        if not allow_search:
            logger.info(f"allow_search=False，跳过工具调用")
            # 返回一个没有 tool_calls 的 AIMessage，触发 tools_condition 返回 "update_evidence"
            return {
                "messages": [AIMessage(content="")],
                "allow_search": False,  # 保持状态
            }

        # 创建绑定工具的 LLM
        llm = LLMFactory.create_agent_llm(tools=tools_list, temperature=0.7)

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

            # 检查是否调用了 tavily_search
            has_tavily_call = any(tc['name'] == 'tavily_search' for tc in response.tool_calls)
            if has_tavily_call:
                # 调用了搜索工具，搜索完成后需要设置 allow_search=False
                logger.info("检测到 tavily_search 调用，本轮搜索完成后将禁止继续搜索")
                return {
                    "messages": [response],
                    "allow_search": False,  # 搜索完成，禁止继续搜索
                }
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

    # 从后往前查找，只处理最近一次工具调用的 ToolMessage
    # 策略：从后往前遍历消息，收集连续的 ToolMessage
    # 跳过空的 AIMessage（由 allow_search=False 产生）
    messages = state["messages"]
    tool_messages = []

    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            tool_messages.insert(0, msg)  # 插入到开头，保持顺序
        elif isinstance(msg, AIMessage):
            # 如果是空 AIMessage，跳过
            if not msg.content or msg.content.strip() == "":
                continue
            else:
                # 遇到有内容的 AIMessage，停止收集
                break
        else:
            # 遇到其他类型的消息，停止收集
            break

    if not tool_messages:
        logger.warning("没有找到 ToolMessage，跳过更新")
        return {}

    logger.info(f"找到 {len(tool_messages)} 个最新 ToolMessage")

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
    prompt = ReviewPrompt.build_user_prompt(
        iterations=iterations,
        max_iterations=max_iterations,
        evidence_count=evidence_count,
    )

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
                        "allow_search": True,  # 允许继续搜索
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
                    "allow_search": True,  # 允许继续搜索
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
                    "allow_search": True,  # 允许继续搜索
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
                "allow_search": True,  # 允许继续搜索
            }
        )


def deep_verify_node(state):
    """深度验证节点

    使用 ZenRows 抓取完整网页内容，执行智能事实溯源分析。

    核心功能:
    1. 抓取完整网页内容
    2. 分析来源可信度
    3. 对比 Tavily snippet 与完整正文
    4. 生成深度验证报告

    Args:
        state: 当前状态

    Returns:
        更新后的状态
    """
    logger.info("节点: deep_verify_node")

    target_url = state.get("target_url")
    claim = state.get("claim")
    evidence_list = state.get("evidence_list", [])
    verification_reports = state.get("verification_reports", [])
    verified_sources = state.get("verified_sources", [])

    logger.info(f"开始深度验证: {target_url}")

    # 找到对应的 Tavily 搜索结果
    target_evidence = next(
        (e for e in evidence_list if e.get("url") == target_url),
        None
    )

    if not target_evidence:
        logger.warning(f"未找到对应的证据: {target_url}")
        return {
            "messages": [
                AIMessage(content=f"⚠️ 未找到对应证据，跳过验证"),
                HumanMessage(content=f"请继续搜索: {claim}")
            ],
            "allow_search": True,
        }

    try:
        # 创建深度验证器
        verifier = DeepVerifier()

        # 执行深度验证
        report = verifier.verify(
            url=target_url,
            tavily_snippet=target_evidence.get("content", ""),
            claim=claim,
        )

        # 格式化报告
        formatted_report = verifier.format_report(report)

        # 打印报告到控制台（用户可见）
        print(formatted_report)
        logger.info(f"深度验证完成: {target_url} (状态: {report['status']})")

        # 更新状态
        verification_reports.append(report)
        if report["status"] in ["success", "partial"]:
            verified_sources.append(target_url)

        # 构建友好消息
        summary_message = DeepVerifyPrompt.build_verification_summary(
            report_count=len(verification_reports),
            latest_url=target_url,
        )

        return {
            "verification_reports": verification_reports,
            "verified_sources": verified_sources,
            "messages": [
                AIMessage(content=formatted_report),  # 将报告添加到消息历史
                AIMessage(content=summary_message),
                HumanMessage(content=f"请继续搜索: {claim}")
            ],
            "allow_search": True,  # 验证后允许继续搜索
        }

    except Exception as e:
        logger.error(f"深度验证失败: {target_url}, 错误: {str(e)}")
        return {
            "messages": [
                AIMessage(content=f"❌ 深度验证失败: {str(e)}"),
                HumanMessage(content=f"请继续搜索: {claim}")
            ],
            "allow_search": True,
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
    conversation_round=state.get("conversation_round", 1)
    logger.info(f"当前对话轮次{conversation_round}")

    logger.debug(f"生成结论: {claim}, 证据数: {len(evidence_list)}, 已验证: {len(verified_sources)}")

    # 使用提示词类构建提示
    system_prompt = VerdictPrompt.SYSTEM_PROMPT
    user_prompt = VerdictPrompt.build_user_prompt(
        claim=claim,
        verified_count=len(verified_sources),
        time_info=time_tool.execute()
    )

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

        # 增加对话轮次

        return {
            "verdict": full_content,
            "messages": [AIMessage(content=f"\n📋 事实核查结论:\n\n{full_content}, 该轮对话结束，当前对话轮次：{conversation_round}")],
            "allow_search": True,
            "conversation_round": conversation_round+1
        }

    except Exception as e:
        logger.error(f"生成结论失败: {str(e)}")
        return {
            "messages": [AIMessage(content=f"❌ 生成结论失败: {str(e)}")],
        }
