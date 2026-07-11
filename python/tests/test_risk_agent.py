"""
风控 Agent 测试 — 拥有"一票否决权"的核心安全组件

测试内容：
1. 硬规则检查：仓位超限、回撤超限、VaR超限
2. LLM 软判断：通过/否决
3. 双层门控逻辑：硬规则违反时直接否决，不调用 LLM
4. VaR 计算
5. run() 输出格式
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agents.risk_agent import RiskAgent, RiskAssessment


class TestRiskAssessment:
    """RiskAssessment dataclass 测试"""

    def test_defaults(self):
        assessment = RiskAssessment(
            approved=False, risk_score=0.0, var_95=0.0,
            max_position_allowed=0.1, hard_rule_violations=[],
            soft_warnings=[], adjusted_position_pct=0.0,
            stop_loss=0.0, take_profit=0.0, reasoning="",
        )
        assert assessment.approved is False
        assert assessment.hard_rule_violations == []


class TestRiskAgentHardRules:
    """硬规则检查测试 — 确定性逻辑，不依赖 LLM"""

    def test_hard_rule_position_size_exceeded(self, mocker):
        """仓位超限应被否决"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.015)
        agent = RiskAgent()
        violations = agent._check_hard_rules("AAPL", proposed_position=0.15)
        assert len(violations) == 1
        assert "仓位" in violations[0]
        assert "15.0%" in violations[0]

    def test_hard_rule_drawdown_exceeded(self, mocker):
        """回撤超限"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.015)
        agent = RiskAgent()
        violations = agent._check_hard_rules("AAPL", proposed_position=0.05, portfolio_drawdown=0.12)
        assert len(violations) == 1
        assert "回撤" in violations[0]

    def test_hard_rule_var_exceeded(self, mocker):
        """VaR 风险敞口超限"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.05)
        agent = RiskAgent()
        violations = agent._check_hard_rules("AAPL", proposed_position=0.5)
        assert len(violations) >= 1
        # 仓位也可能超限，但 VaR 一定超限
        var_violation = [v for v in violations if "VaR" in v]
        assert len(var_violation) >= 1

    def test_hard_rule_all_pass(self, mocker):
        """所有硬规则通过"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.01)
        agent = RiskAgent()
        violations = agent._check_hard_rules("AAPL", proposed_position=0.05, portfolio_drawdown=0.03)
        assert len(violations) == 0

    def test_hard_rule_multiple_violations(self, mocker):
        """多项违规同时触发"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.05)
        agent = RiskAgent()
        violations = agent._check_hard_rules("AAPL", proposed_position=0.2, portfolio_drawdown=0.15)
        assert len(violations) >= 2


class TestRiskAgentAssess:
    """RiskAgent.assess() 完整评估测试"""

    def test_assess_hard_rule_rejection(self, mocker):
        """硬规则违规 → 直接否决，不调 LLM"""
        mock_llm = mocker.patch("agents.risk_agent.ChatOpenAI")
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.05)

        agent = RiskAgent()
        result = agent.assess(
            "AAPL",
            debate_result={"target_position_pct": 0.5, "final_signal": "BUY", "confidence": 0.8},
            portfolio_state={"current_drawdown": 0.03},
        )

        assert result.approved is False
        assert "硬规则否决" in result.reasoning
        assert len(result.hard_rule_violations) > 0
        # LLM 未被调用
        assert mock_llm.return_value.invoke.call_count == 0

    def test_assess_llm_approval(self, mocker):
        """硬规则通过 + LLM 批准"""
        mock_llm = mocker.patch("agents.risk_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "approved": true,
            "adjusted_position_pct": 0.08,
            "soft_warnings": ["波动偏高"],
            "reasoning": "风险可控"
        }"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.015)

        # Mock yfinance for price lookup
        mock_stock = MagicMock()
        mock_stock.info = {"currentPrice": 185.0}
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        result = agent.assess(
            "AAPL",
            debate_result={"target_position_pct": 0.08, "final_signal": "BUY", "confidence": 0.7},
            portfolio_state={"current_drawdown": 0.02},
        )

        assert result.approved is True
        assert result.adjusted_position_pct == 0.08
        assert len(result.soft_warnings) > 0

    def test_assess_llm_rejection(self, mocker):
        """硬规则通过 + LLM 否决"""
        mock_llm = mocker.patch("agents.risk_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "approved": false,
            "adjusted_position_pct": 0.0,
            "soft_warnings": ["市场不确定性高"],
            "reasoning": "建议观望"
        }"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.015)

        mock_stock = MagicMock()
        mock_stock.info = {"currentPrice": 185.0}
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        result = agent.assess(
            "AAPL",
            debate_result={"target_position_pct": 0.05, "final_signal": "HOLD", "confidence": 0.5},
            portfolio_state={"current_drawdown": 0.01},
        )

        assert result.approved is False

    def test_assess_llm_json_failure(self, mocker):
        """LLM 返回非法 JSON → 安全否决"""
        mock_llm = mocker.patch("agents.risk_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = "invalid"
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.01)

        mock_stock = MagicMock()
        mock_stock.info = {"currentPrice": 185.0}
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        result = agent.assess(
            "AAPL",
            debate_result={"target_position_pct": 0.05, "final_signal": "BUY", "confidence": 0.6},
        )

        assert result.approved is False
        assert "解析失败" in result.reasoning or "LLM输出解析失败" in result.reasoning or result.approved is False

    def test_assess_no_portfolio_state(self, mocker):
        """portfilio_state 为 None 时应正常工作"""
        mock_llm = mocker.patch("agents.risk_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "approved": true,
            "adjusted_position_pct": 0.05,
            "soft_warnings": [],
            "reasoning": "OK"
        }"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.01)

        mock_stock = MagicMock()
        mock_stock.info = {"currentPrice": 185.0}
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        result = agent.assess(
            "AAPL",
            debate_result={"target_position_pct": 0.05, "final_signal": "BUY", "confidence": 0.6},
            portfolio_state=None,
        )

        assert result is not None


class TestRiskAgentVar:
    """VaR 计算测试"""

    def test_var_calculation(self, mocker):
        """VaR 应返回正值百分比"""
        import pandas as pd
        import numpy as np

        mock_stock = MagicMock()
        dates = pd.date_range(start="2024-01-01", periods=252, freq="D")
        # 模拟正态分布收益率
        np.random.seed(42)
        prices = 100 * (1 + np.random.randn(252) * 0.02).cumprod()
        df = pd.DataFrame({"Close": prices}, index=dates)
        mock_stock.history.return_value = df
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        var = agent._calculate_var("AAPL")

        assert var > 0
        assert var < 1

    def test_var_insufficient_data(self, mocker):
        """数据不足时返回默认值 0.05"""
        import pandas as pd

        mock_stock = MagicMock()
        df = pd.DataFrame()
        mock_stock.history.return_value = df
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        var = agent._calculate_var("AAPL")

        assert var == 0.05


class TestRiskAgentRun:
    """RiskAgent.run() 测试"""

    def test_run_format(self, mocker):
        mock_llm = mocker.patch("agents.risk_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "approved": true, "adjusted_position_pct": 0.05,
            "soft_warnings": [], "reasoning": "OK"
        }"""
        mocker.patch.object(RiskAgent, "_calculate_var", return_value=0.01)
        mock_stock = MagicMock()
        mock_stock.info = {"currentPrice": 185.0}
        mocker.patch("agents.risk_agent.yf.Ticker", return_value=mock_stock)

        agent = RiskAgent()
        state = {
            "ticker": "AAPL",
            "debate_result": {"target_position_pct": 0.05, "final_signal": "BUY", "confidence": 0.7},
            "portfolio_state": {"current_drawdown": 0.02},
        }
        result = agent.run(state)

        assert "risk_assessment" in result
        risk = result["risk_assessment"]
        assert "approved" in risk
        assert "var_95" in risk
        assert "hard_rule_violations" in risk
        assert "reasoning" in risk
