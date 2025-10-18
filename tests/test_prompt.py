"""提示词模块测试"""

import pytest
from agent.prompt import ChatbotPrompt, ReviewPrompt, VerdictPrompt


class TestChatbotPrompt:
    """ChatbotPrompt 测试类"""

    def test_build_system_prompt_basic(self):
        """测试基本系统提示构建"""
        prompt = ChatbotPrompt.build_system_prompt(
            claim="测试声明",
            iterations=0,
            max_iterations=3,
            allow_search=True,
            time_info=None,
        )

        # 验证基本元素存在
        assert "测试声明" in prompt
        assert "1/3" in prompt
        assert "允许搜索: 是" in prompt
        assert "时间信息: 无" in prompt
        assert "tavily_search" in prompt
        assert "get_current_time" in prompt

    def test_build_system_prompt_with_time_info(self):
        """测试带时间信息的系统提示"""
        time_info = "当前时间: 2025-10-17 (星期四)"
        prompt = ChatbotPrompt.build_system_prompt(
            claim="nvidia今天是不是有什么大事",
            iterations=1,
            max_iterations=3,
            allow_search=True,
            time_info=time_info,
        )

        # 验证时间信息被正确包含
        assert time_info in prompt
        assert "2/3" in prompt

    def test_build_system_prompt_no_search_allowed(self):
        """测试不允许搜索的系统提示"""
        prompt = ChatbotPrompt.build_system_prompt(
            claim="测试",
            iterations=2,
            max_iterations=3,
            allow_search=False,
        )

        # 验证搜索限制
        assert "允许搜索: 否" in prompt
        assert "3/3" in prompt


class TestReviewPrompt:
    """ReviewPrompt 测试类"""

    def test_build_user_prompt(self):
        """测试用户选择提示构建"""
        prompt = ReviewPrompt.build_user_prompt(
            iterations=1,
            max_iterations=3,
            evidence_count=5,
        )

        # 验证状态信息
        assert "1/3" in prompt
        assert "5 条" in prompt
        assert "1. 继续搜索更多证据" in prompt
        assert "2. 深度验证" in prompt
        assert "3. 生成最终结论" in prompt


class TestVerdictPrompt:
    """VerdictPrompt 测试类"""

    def test_system_prompt(self):
        """测试系统提示常量"""
        prompt = VerdictPrompt.SYSTEM_PROMPT

        # 验证结论格式要求
        assert "事实核查专家" in prompt
        assert "结论" in prompt
        assert "可信度" in prompt
        assert "关键支持证据" in prompt
        assert "建议" in prompt

    def test_build_user_prompt(self):
        """测试用户提示构建"""
        prompt = VerdictPrompt.build_user_prompt(
            claim="测试声明",
            verified_count=3,
        )

        # 验证声明和验证来源数
        assert "测试声明" in prompt
        assert "3 个" in prompt
        assert "事实核查" in prompt
