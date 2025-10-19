#!/usr/bin/env python3
"""项目主入口

提供事实核查 Agent 的命令行交互界面，支持无限次 interrupt 和流式输出。

核心设计：
- 使用 while 循环处理 interrupt，避免嵌套 for 循环的深度限制
- 每次 interrupt 后更新输入为 Command(resume=user_feedback)
- 支持无限次用户交互（继续搜索、深度验证、生成报告）
"""

import sys
import json
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command

from agent import graph
from agent.config import config
from agent.logger import setup_logger

logger = setup_logger(__name__, level=config.log_level)


def format_search_results(content: str) -> str:
    """格式化搜索结果为用户友好的输出

    Args:
        content: 工具调用的原始 JSON 结果

    Returns:
        格式化后的可读文本
    """
    try:
        data = json.loads(content)

        # 检查是否是 Tavily 搜索结果
        if isinstance(data, dict) and "results" in data:
            results = data.get("results", [])
            if not results:
                return "🔍 未找到相关搜索结果"

            output_lines = [f"\n🔍 搜索结果（共 {len(results)} 条）:\n"]

            for idx, result in enumerate(results, 1):
                title = result.get("title", "无标题")
                url = result.get("url", "")
                content_snippet = result.get("content", "")
                score = result.get("score", 0)

                output_lines.append(f"【{idx}】{title}")
                output_lines.append(f"   📎 {url}")
                output_lines.append(f"   📝 {content_snippet[:150]}..." if len(content_snippet) > 150 else f"   📝 {content_snippet}")
                output_lines.append(f"   ⭐ 相关度: {score:.2f}\n")

            return "\n".join(output_lines)

        # 如果不是 Tavily 结果，返回原始内容
        return content

    except json.JSONDecodeError:
        # 不是 JSON，直接返回原始内容
        return content


def process_graph_events(input_data, config_dict):
    """处理图执行事件，支持无限次 interrupt

    使用 while 循环递归处理 interrupt，避免嵌套 for 循环的深度限制。

    Args:
        input_data: 初始状态或 Command 对象
        config_dict: LangGraph 配置字典
    """
    # 使用 while 循环持续处理，直到没有 interrupt
    while True:
        has_interrupt = False

        # 流式处理当前输入
        for event in graph.stream(input_data, config_dict, stream_mode="updates"):
            logger.debug(f"收到事件: {event}")

            # 处理每个节点的输出
            for node_name, node_output in event.items():
                if node_name == "__interrupt__":
                    # 遇到 interrupt，设置标记
                    has_interrupt = True
                    logger.info("遇到 interrupt，等待用户输入")

                    # 获取 interrupt 的值（提示信息）
                    interrupt_info = node_output[0]
                    prompt = interrupt_info.value if hasattr(interrupt_info, 'value') else str(interrupt_info)

                    print(f"\n{'='*70}")
                    print(prompt)
                    print(f"{'='*70}")

                    # 获取用户反馈
                    user_feedback = input("👤 您的反馈: ").strip()

                    if not user_feedback:
                        user_feedback = "3"  # 默认生成结论

                    logger.info(f"用户反馈: {user_feedback}")

                    # 更新输入为 Command(resume=user_feedback)
                    # 下一轮 while 循环会用这个输入继续执行
                    input_data = Command(resume=user_feedback)
                    print("\n🔄 恢复执行...\n")

                    # 跳出当前事件循环，进入下一轮 while 循环
                    break

                else:
                    # 正常节点输出
                    if node_output is not None and "messages" in node_output:
                        for msg in node_output["messages"]:
                            if hasattr(msg, "content") and msg.content and msg.content.strip():
                                # 处理工具调用结果
                                if isinstance(msg, ToolMessage):
                                    # 格式化搜索结果并打印
                                    formatted = format_search_results(msg.content)
                                    print(formatted)
                                else:
                                    # 深度验证报告直接打印（不添加🤖前缀）
                                    if "深度验证报告" in msg.content:
                                        print(msg.content)
                                    else:
                                        print(f"🤖 {msg.content}")

            # 如果遇到 interrupt，跳出事件循环
            if has_interrupt:
                break

        # 如果没有遇到 interrupt，说明流程已完成，退出 while 循环
        if not has_interrupt:
            break


def run_fact_check_agent():
    """运行事实核查 Agent"""
    print("=" * 70)
    print("🔍 Fact-Check Agent - 多轮验证搜索（事实核查）")
    print("=" * 70)
    print(f"📌 LLM 模型: {config.llm.model}")
    print(f"📌 搜索引擎: Tavily")
    print(f"📌 功能特性: Interrupt + Command + Checkpoint 恢复")
    print("📌 输入 'quit' 或 'exit' 退出")
    print("=" * 70)
    print()

    # 配置字典（包含 thread_id）
    config_dict = config.checkpoint.to_dict()

    while True:
        try:
            # 获取用户输入
            user_input = input("👤 请输入待核查的声明/问题: ").strip()

            if not user_input:
                continue

            # 退出命令
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\n👋 再见！")
                break

            # 初始化状态
            initial_state = {
                "messages": [HumanMessage(content=user_input)],
                "claim": user_input,
                "search_iterations": 0,
                "max_iterations": 3,
                "evidence_list": [],
                "verified_sources": [],
            }

            logger.info(f"开始处理: {user_input}")

            # 使用新的事件处理函数，支持无限次 interrupt
            print("\n" + "=" * 70)
            process_graph_events(initial_state, config_dict)
            print("\n" + "=" * 70 + "\n")

        except KeyboardInterrupt:
            print("\n\n👋 收到中断信号，退出中...")
            break
        except Exception as e:
            logger.error(f"处理时出错: {str(e)}", exc_info=True)
            print(f"\n❌ 错误: {str(e)}\n")


def main():
    """主函数"""
    try:
        # 验证配置
        config.validate()

        # 运行事实核查 Agent
        run_fact_check_agent()

    except Exception as e:
        logger.error(f"启动失败: {str(e)}", exc_info=True)
        print(f"\n❌ 启动失败: {str(e)}")
        print("请检查 .env 配置文件")
        sys.exit(1)


if __name__ == "__main__":
    main()
