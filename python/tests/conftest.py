"""
Pytest 共享配置 - Mock LLM + 通用 Fixtures

测试策略：
1. 所有 LLM 调用都被 mock，不依赖真实 API Key
2. 每个 Agent 测试覆盖：正常返回、JSON解析失败、边界值
3. 全链路测试覆盖 LangGraph 编排的正确性
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pytest_mock import MockerFixture


# ============================================================
# Mock LLM 响应工厂
# ============================================================

class MockLLMResponse:
    """模拟 LangChain LLM 的返回对象"""

    def __init__(self, content: str):
        self.content = content


# ============================================================
# Fixtures: 预设 LLM 返回的 JSON
# ============================================================

@pytest.fixture
def mock_fundamental_llm_response() -> str:
    """基本面 Agent 的标准 LLM 返回"""
    return """{
        "score": 7.5,
        "signal": "BUY",
        "reasoning": "PE合理、ROE高于20%、营收增长稳健，基本面良好"
    }"""


@pytest.fixture
def mock_technical_llm_response() -> str:
    """技术面 Agent 的标准 LLM 返回"""
    return """{
        "score": 6.5,
        "signal": "BUY",
        "reasoning": "MACD金叉、RSI中性区间、价格在布林带中轨附近"
    }"""


@pytest.fixture
def mock_sentiment_llm_response() -> str:
    """情绪面 Agent 的标准 LLM 返回"""
    return """{
        "score": 5.5,
        "signal": "HOLD",
        "reasoning": "新闻情绪中性偏正面，机构持仓稳定"
    }"""


@pytest.fixture
def mock_bull_response() -> str:
    """辩论 Agent - Bull 方返回"""
    return """{
        "arguments": ["基本面强劲，PE合理且ROE>20%", "技术面MACD金叉确认上升趋势", "行业龙头地位稳固"],
        "confidence": 0.8
    }"""


@pytest.fixture
def mock_bear_response() -> str:
    """辩论 Agent - Bear 方返回"""
    return """{
        "arguments": ["估值处于历史高位", "RSI接近70超买区域", "市场整体情绪偏谨慎"],
        "confidence": 0.6
    }"""


@pytest.fixture
def mock_judge_response() -> str:
    """辩论 Agent - Judge 裁决返回"""
    return """{
        "final_signal": "BUY",
        "confidence": 0.75,
        "reasoning": "综合多空双方论点，基本面和技术面均支持买入，情绪面中性。建议建仓30%",
        "recommended_action": "建仓30%",
        "target_position_pct": 0.3
    }"""


@pytest.fixture
def mock_risk_llm_response() -> str:
    """风控 Agent 的 LLM 返回（软判断通过）"""
    return """{
        "approved": true,
        "adjusted_position_pct": 0.08,
        "soft_warnings": ["市场波动率偏高，建议分批建仓"],
        "reasoning": "硬规则全部通过，LLM软判断认为风险可控"
    }"""


@pytest.fixture
def mock_risk_reject_llm_response() -> str:
    """风控 Agent 的 LLM 返回（软判断否决）"""
    return """{
        "approved": false,
        "adjusted_position_pct": 0.0,
        "soft_warnings": ["市场不确定性高", "板块轮动风险"],
        "reasoning": "当前市场环境不确定性较高，建议观望"
    }"""


# ============================================================
# Fixtures: 预设 Agent 分析结果
# ============================================================

@pytest.fixture
def sample_analyses() -> list[dict[str, Any]]:
    """三个分析Agent的标准输出"""
    return [
        {
            "agent": "fundamental",
            "ticker": "AAPL",
            "score": 7.5,
            "signal": "BUY",
            "reasoning": "基本面良好",
            "data": {"pe_ratio": 28.5, "pb_ratio": 6.2, "roe": 0.35},
        },
        {
            "agent": "technical",
            "ticker": "AAPL",
            "score": 6.5,
            "signal": "BUY",
            "reasoning": "技术面偏多",
            "data": {"rsi": 55.0, "macd_histogram": 0.15, "current_price": 185.0},
        },
        {
            "agent": "sentiment",
            "ticker": "AAPL",
            "score": 5.5,
            "signal": "HOLD",
            "reasoning": "情绪面中性",
            "data": {"news_sentiment": 0.2, "news_count": 15},
        },
    ]


@pytest.fixture
def sample_debate_result() -> dict[str, Any]:
    """辩论 Agent 的标准输出"""
    return {
        "bull_arguments": ["基本面强劲", "技术面金叉"],
        "bear_arguments": ["估值偏高", "RSI接近超买"],
        "final_signal": "BUY",
        "confidence": 0.75,
        "reasoning": "基本面和技术面支持买入",
        "recommended_action": "建仓30%",
        "target_position_pct": 0.3,
    }


@pytest.fixture
def sample_risk_assessment_passed() -> dict[str, Any]:
    """风控通过的结果"""
    return {
        "approved": True,
        "risk_score": 1.5,
        "var_95": 0.015,
        "hard_rule_violations": [],
        "soft_warnings": ["市场波动率偏高"],
        "adjusted_position_pct": 0.08,
        "stop_loss": 175.75,
        "take_profit": 212.75,
        "reasoning": "风险可控",
    }


@pytest.fixture
def sample_risk_assessment_rejected() -> dict[str, Any]:
    """风控否决的结果"""
    return {
        "approved": False,
        "risk_score": 5.0,
        "var_95": 0.035,
        "hard_rule_violations": ["单票仓位10.0%超过限制10.0%"],
        "soft_warnings": [],
        "adjusted_position_pct": 0.0,
        "stop_loss": 0.0,
        "take_profit": 0.0,
        "reasoning": "硬规则否决: 仓位超限",
    }


# ============================================================
# Fixtures: 辅助 mock 工具
# ============================================================

@pytest.fixture
def mock_env(monkeypatch):
    """模拟环境变量"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4")
    return monkeypatch


# ============================================================
# 全局 Mock：让所有 Agent 的 LLM 调用都返回 mock 数据
# ============================================================

@pytest.fixture
def auto_mock_llm():
    """
    Mock 所有 Agent 中的 ChatOpenAI.invoke() 方法。
    需要时在测试方法中引入此 fixture：

    def test_xxx(self, auto_mock_llm):
        ...

    默认 invoke() 返回一个 mock 响应。
    """
    with patch(
        "langchain_openai.ChatOpenAI",
        autospec=True,
    ) as mock_chat:
        mock_instance = MagicMock()
        mock_instance.invoke.return_value = MockLLMResponse(
            '{"score": 6.0, "signal": "HOLD", "reasoning": "mock分析结果"}'
        )
        mock_chat.return_value = mock_instance
        yield mock_chat
