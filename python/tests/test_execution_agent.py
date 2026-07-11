"""
执行 Agent 测试

测试内容：
1. execute() 风控拒绝 → 不执行
2. execute() HOLD 信号 → 不执行
3. execute() BUY/SELL 信号 → 下单执行（dry_run 模式）
4. _calculate_quantity() 计算正确性
5. _calculate_limit_price() 滑点控制
6. run() 输出格式
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agents.execution_agent import ExecutionAgent, ExecutionResult


class TestExecutionResult:
    """ExecutionResult dataclass 测试"""

    def test_defaults(self):
        result = ExecutionResult(
            order_id="", ticker="AAPL", side="none", quantity=0,
            order_type="none", limit_price=None, status="REJECTED",
            filled_price=None, filled_at=None, slippage=0.0,
            message="test",
        )
        assert result.status == "REJECTED"
        assert result.slippage == 0.0


class TestExecutionAgentExecute:
    """ExecutionAgent.execute() 测试"""

    def test_execute_risk_rejected(self, mocker):
        """风控拒绝 -> 不执行"""
        agent = ExecutionAgent(dry_run=True)
        result = agent.execute(
            ticker="AAPL",
            risk_assessment={"approved": False, "reasoning": "仓位超限"},
            debate_result={},
        )
        assert result.status == "REJECTED"
        assert result.quantity == 0
        assert result.side == "none"

    def test_execute_hold_signal(self, mocker):
        """HOLD 信号 -> 不操作"""
        agent = ExecutionAgent(dry_run=True)
        result = agent.execute(
            ticker="AAPL",
            risk_assessment={"approved": True},
            debate_result={"final_signal": "HOLD"},
        )
        assert result.status == "NO_ACTION"
        assert result.side == "hold"

    def test_execute_buy_dry_run(self, mocker):
        """BUY 信号 -> 模拟买入"""
        mocker.patch("yfinance.Ticker")
        agent = ExecutionAgent(dry_run=True)
        result = agent.execute(
            ticker="AAPL",
            risk_assessment={
                "approved": True,
                "adjusted_position_pct": 0.1,
                "reasoning": "OK",
            },
            debate_result={"final_signal": "BUY", "target_position_pct": 0.1},
            portfolio_value=1_000_000,
            current_price=185.0,
        )
        assert result.status == "FILLED_DRY_RUN"
        assert result.side == "buy"
        assert result.quantity > 0
        assert result.limit_price is not None
        # 验证下单量：1_000_000 * 0.1 / 185 ≈ 540
        expected_qty = int(1_000_000 * 0.1 / 185.0)
        assert result.quantity == expected_qty

    def test_execute_sell_dry_run(self, mocker):
        """SELL 信号 -> 模拟卖出"""
        agent = ExecutionAgent(dry_run=True)
        result = agent.execute(
            ticker="AAPL",
            risk_assessment={"approved": True, "adjusted_position_pct": 0.05},
            debate_result={"final_signal": "SELL"},
            portfolio_value=1_000_000,
            current_price=185.0,
        )
        assert result.status == "FILLED_DRY_RUN"
        assert result.side == "sell"

    def test_execute_zero_quantity(self, mocker):
        """price=0 时 quantity=0"""
        agent = ExecutionAgent(dry_run=True)
        result = agent.execute(
            ticker="AAPL",
            risk_assessment={"approved": True, "adjusted_position_pct": 0.1},
            debate_result={"final_signal": "BUY"},
            current_price=0,
        )
        assert result.status == "ZERO_QTY"
        assert result.quantity == 0


class TestExecutionAgentHelpers:
    """辅助方法测试"""

    def test_calculate_quantity(self):
        agent = ExecutionAgent(dry_run=True)
        qty = agent._calculate_quantity("AAPL", 0.1, 1_000_000, 185.0)
        assert qty == int(1_000_000 * 0.1 / 185.0)
        assert qty > 0

    def test_calculate_quantity_zero_price(self):
        agent = ExecutionAgent(dry_run=True)
        qty = agent._calculate_quantity("AAPL", 0.1, 1_000_000, 0)
        assert qty == 0

    def test_calculate_quantity_small_position(self):
        agent = ExecutionAgent(dry_run=True)
        qty = agent._calculate_quantity("AAPL", 0.001, 1_000, 185.0)
        assert qty == 0  # 不足1股

    def test_limit_price_buy(self):
        agent = ExecutionAgent(dry_run=True)
        price = agent._calculate_limit_price(100.0, "buy")
        # 买入限价应略高于市价（0.2%滑点）
        assert price == 100.20

    def test_limit_price_sell(self):
        agent = ExecutionAgent(dry_run=True)
        price = agent._calculate_limit_price(100.0, "sell")
        # 卖出限价应略低于市价
        assert price == 99.80


class TestExecutionAgentRun:
    """ExecutionAgent.run() LangGraph 节点测试"""

    def test_run_format(self, mocker):
        mock_stock = mocker.MagicMock()
        mock_stock.info = {"currentPrice": 185.0, "regularMarketPrice": 185.0}
        mocker.patch("yfinance.Ticker", return_value=mock_stock)
        agent = ExecutionAgent(dry_run=True)
        state = {
            "ticker": "AAPL",
            "risk_assessment": {"approved": True, "adjusted_position_pct": 0.1},
            "debate_result": {"final_signal": "BUY"},
            "portfolio_value": 1_000_000,
        }
        result = agent.run(state)

        assert "execution_result" in result
        exec_result = result["execution_result"]
        assert exec_result["status"] == "FILLED_DRY_RUN"
        assert exec_result["ticker"] == "AAPL"
        assert exec_result["side"] == "buy"

    def test_run_risk_rejected(self, mocker):
        mock_stock = mocker.MagicMock()
        mock_stock.info = {"currentPrice": 185.0}
        mocker.patch("yfinance.Ticker", return_value=mock_stock)
        agent = ExecutionAgent(dry_run=True)
        state = {
            "ticker": "AAPL",
            "risk_assessment": {"approved": False, "reasoning": "否决"},
            "debate_result": {},
        }
        result = agent.run(state)

        assert result["execution_result"]["status"] == "REJECTED"
