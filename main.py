#!/usr/bin/env python3
"""项目主入口

提供命令行交互式聊天界面。
"""

import sys
from typing import Optional

from agent import graph
from agent.config import config
from agent.logger import setup_logger

logger = setup_logger(__name__, level=config.log_level)


def run_interactive_chat():
    """运行交互式聊天"""
    print("=" * 60)
    print("🤖 WebSearch Chatbot - 网络搜索聊天机器人")
    print("=" * 60)
    print(f"📌 LLM 模型: {config.llm.model}")
    print(f"📌 支持工具: Tavily 网络搜索")
    print("📌 输入 'quit' 或 'exit' 退出")
    print("=" * 60)
    print()

    messages = []

    while True:
        try:
            # 获取用户输入
            user_input = input("👤 You: ").strip()

            if not user_input:
                continue

            # 退出命令
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\n👋 再见！")
                break

            # 添加用户消息
            messages.append(("user", user_input))

            # 调用图执行
            logger.info(f"处理用户输入: {user_input}")
            result = graph.invoke(
                {"messages": messages},
                config.checkpoint.to_dict(),
            )

            # 获取最后的助手回复
            if result and "messages" in result:
                messages = result["messages"]
                last_message = messages[-1]

                # 提取消息内容
                if hasattr(last_message, "content"):
                    assistant_reply = last_message.content
                else:
                    assistant_reply = str(last_message)

                print(f"\n🤖 Assistant: {assistant_reply}\n")

        except KeyboardInterrupt:
            print("\n\n👋 收到中断信号，退出中...")
            break
        except Exception as e:
            logger.error(f"处理消息时出错: {str(e)}", exc_info=True)
            print(f"\n❌ 错误: {str(e)}\n")


def main():
    """主函数"""
    try:
        # 验证配置
        config.validate()

        # 运行交互式聊天
        run_interactive_chat()

    except Exception as e:
        logger.error(f"启动失败: {str(e)}", exc_info=True)
        print(f"\n❌ 启动失败: {str(e)}")
        print("请检查 .env 配置文件")
        sys.exit(1)


if __name__ == "__main__":
    main()
