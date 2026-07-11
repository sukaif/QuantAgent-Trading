"""
组合优化 Agent 测试（个人定制新增模块）
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agents.portfolio_agent import PortfolioAgent, PortfolioOptimization


class TestPortfolioOptimization:
    def test_defaults(self):
        po = PortfolioOptimization(
            ticker="AAPL",
            optimal_position_pct=0.0,
            industry_exposure_pct=0.0,
            correlation_risk="LOW",
            diversification_score=5.0,
            rebalance_suggested=False,
            reasoning="test",
        )
        assert po.ticker == "AAPL"
        assert po.diversification_score == 5.0


class TestPortfolioAgent:
    def test_optimize_success(self, mocker):
        mock_llm = mocker.patch("agents.portfolio_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "optimal_position_pct": 0.08,
            "diversification_score": 7.0,
            "correlation_risk": "LOW",
            "rebalance_suggested": false,
            "reasoning": "行业分散度良好，建议维持仓位"
        }"""

        mocker.patch.object(
            PortfolioAgent, "calculate_industry_exposure",
            return_value=("Technology", 0.0),
        )

        agent = PortfolioAgent()
        result = agent.optimize("AAPL", 0.1)

        assert isinstance(result, PortfolioOptimization)
        assert result.optimal_position_pct == 0.08
        assert result.diversification_score == 7.0
        assert result.correlation_risk == "LOW"

    def test_optimize_with_existing_positions(self, mocker):
        mock_llm = mocker.patch("agents.portfolio_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "optimal_position_pct": 0.05,
            "diversification_score": 4.0,
            "correlation_risk": "HIGH",
            "rebalance_suggested": true,
            "reasoning": "同行业暴露过高，建议降低仓位"
        }"""

        mocker.patch.object(
            PortfolioAgent, "calculate_industry_exposure",
            return_value=("Technology", 0.0),
        )

        agent = PortfolioAgent()
        existing = [
            {"ticker": "MSFT", "position_pct": 0.15, "sector": "Technology"},
            {"ticker": "GOOG", "position_pct": 0.10, "sector": "Technology"},
        ]
        result = agent.optimize("AAPL", 0.1, existing)

        assert result.rebalance_suggested is True
        assert result.correlation_risk == "HIGH"

    def test_optimize_llm_failure(self, mocker):
        mock_llm = mocker.patch("agents.portfolio_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = "invalid"

        mocker.patch.object(
            PortfolioAgent, "calculate_industry_exposure",
            return_value=("Finance", 0.0),
        )

        agent = PortfolioAgent()
        result = agent.optimize("AAPL", 0.1)

        # LLM解析失败时，应保守降级到80%建议仓位
        assert abs(result.optimal_position_pct - 0.08) < 1e-9
        assert "解析失败" in result.reasoning

    def test_calculate_industry_exposure(self, mocker):
        mock_stock = MagicMock()
        mock_stock.info = {"sector": "Technology"}
        mocker.patch("yfinance.Ticker", return_value=mock_stock)

        agent = PortfolioAgent()
        sector, exposure = agent.calculate_industry_exposure("AAPL")
        assert sector == "Technology"
        assert exposure == 0.0

    def test_calculate_industry_exposure_error(self, mocker):
        mocker.patch("yfinance.Ticker",
                     side_effect=Exception("API error"))

        agent = PortfolioAgent()
        sector, exposure = agent.calculate_industry_exposure("INVALID")
        assert sector == "Unknown"
        assert exposure == 0.0

    def test_run_format(self, mocker):
        mock_llm = mocker.patch("agents.portfolio_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "optimal_position_pct": 0.08,
            "diversification_score": 7.0,
            "correlation_risk": "LOW",
            "rebalance_suggested": false,
            "reasoning": "OK"
        }"""
        mocker.patch.object(PortfolioAgent, "calculate_industry_exposure",
                            return_value=("Tech", 0.0))

        agent = PortfolioAgent()
        state = {
            "ticker": "AAPL",
            "risk_assessment": {"adjusted_position_pct": 0.1},
        }
        result = agent.run(state)

        assert "portfolio_optimization" in result
        opt = result["portfolio_optimization"]
        assert opt["optimal_position_pct"] == 0.08
        assert opt["diversification_score"] == 7.0
