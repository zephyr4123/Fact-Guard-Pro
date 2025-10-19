#!/usr/bin/env python3
"""项目主入口

提供事实核查 Agent 的命令行交互界面，支持 interrupt 和流式输出。
"""

import sys
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent import graph
from agent.config import config
from agent.logger import setup_logger

logger = setup_logger(__name__, level=config.log_level)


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

            # 使用流式调用
            print("\n" + "=" * 70)
            for event in graph.stream(initial_state,config_dict, stream_mode="updates"):
                logger.debug(f"收到事件: {event}")
                # if "messages" in event:
                #     event["messages"][-1].pretty_print()
                # print(event)

                # 处理节点更新
                for node_name, node_output in event.items():
                    if node_name == "__interrupt__":
                        # 遇到 interrupt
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
                            user_feedback = "3"  # 默认继续搜索

                        logger.info(f"用户反馈: {user_feedback}")

                        # 使用 Command 恢复执行
                        # 传入用户反馈作为输入，节点会根据反馈返回 Command
                        print("\n🔄 恢复执行...\n")

                        # 继续流式处理（传入用户反馈）
                        for resume_event in graph.stream(
                            Command(resume=user_feedback),
                            config_dict,
                            stream_mode="updates"
                        ):
                            logger.debug(f"恢复事件: {resume_event}")

                            # 处理嵌套的 interrupt
                            for resume_node, resume_output in resume_event.items():
                                if resume_node == "__interrupt__":
                                    # 嵌套的 interrupt，递归处理
                                    logger.info("遇到嵌套 interrupt，等待用户输入")

                                    # 获取 interrupt 的值（提示信息）
                                    interrupt_info = resume_output[0]
                                    nested_prompt = interrupt_info.value if hasattr(interrupt_info, 'value') else str(interrupt_info)

                                    print(f"\n{'='*70}")
                                    print(nested_prompt)
                                    print(f"{'='*70}")

                                    # 获取用户反馈
                                    nested_feedback = input("👤 您的反馈: ").strip()

                                    if not nested_feedback:
                                        nested_feedback = "3"  # 默认生成结论

                                    logger.info(f"用户反馈: {nested_feedback}")

                                    # 递归恢复执行
                                    print("\n🔄 恢复执行...\n")

                                    for nested_event in graph.stream(
                                        Command(resume=nested_feedback),
                                        config_dict,
                                        stream_mode="updates"
                                    ):
                                        logger.debug(f"嵌套恢复事件: {nested_event}")

                                        for nested_node, nested_output in nested_event.items():
                                            # 检查 nested_output 是否为 None
                                            if nested_output is not None and "messages" in nested_output:
                                                for msg in nested_output["messages"]:
                                                    if hasattr(msg, "content"):
                                                        print(f"🤖 {msg.content}")

                                else:
                                    # 正常节点输出
                                    if resume_output is not None and "messages" in resume_output:
                                        for msg in resume_output["messages"]:
                                            if hasattr(msg, "content"):
                                                print(f"🤖 {msg.content}")

                    else:
                        # 正常节点输出
                        # 检查 node_output 是否为 None
                        if node_output is not None and "messages" in node_output:
                            for msg in node_output["messages"]:
                                if hasattr(msg, "content"):
                                    print(f"🤖 {msg.content}")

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
