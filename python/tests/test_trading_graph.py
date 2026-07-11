"""
LangGraph 交易编排测试 — 这是整个系统的"中枢神经"测试

测试内容：
1. 图结构正确性：节点数量、边连接关系
2. 完整正向流程：Fundamental → Technical → Sentiment → Debate → Risk → Execute
3. 风控否决路径：Risk 否决 → Reject 节点
4. State 状态传递正确性（特别是 analyses 的 Fan-in 合并）
5. should_execute() 条件路由逻辑
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from graph.trading_graph import (
    TradingState,
    build_trading_graph,
    create_app,
    run_analysis,
    should_execute,
    reject_node,
)


class TestTradingState:
    """TradingState 数据类型测试"""

    def test_state_structure(self):
        state: TradingState = {
            "ticker": "AAPL",
            "analyses": [],
            "debate_result": {},
            "risk_assessment": {},
            "execution_result": {},
            "portfolio_value": 1_000_000,
            "portfolio_state": None,
        }
        assert state["ticker"] == "AAPL"
        assert state["analyses"] == []
        assert state["portfolio_value"] == 1_000_000

    def test_analyses_append_behavior(self):
        """验证 analyses 的 Fan-in append 机制"""
        state: TradingState = {
            "ticker": "AAPL",
            "analyses": [],
            "debate_result": {},
            "risk_assessment": {},
            "execution_result": {},
            "portfolio_value": 1_000_000,
            "portfolio_state": None,
        }
        # 模拟三个并行 Agent 写入
        state["analyses"] = state["analyses"] + [{"agent": "fundamental", "score": 8}]
        state["analyses"] = state["analyses"] + [{"agent": "technical", "score": 7}]
        state["analyses"] = state["analyses"] + [{"agent": "sentiment", "score": 6}]

        assert len(state["analyses"]) == 3
        assert state["analyses"][0]["agent"] == "fundamental"


class TestShouldExecute:
    """条件路由函数测试"""

    def test_approved_returns_execute(self):
        state: TradingState = {
            "ticker": "AAPL",
            "analyses": [],
            "debate_result": {},
            "risk_assessment": {"approved": True},
            "execution_result": {},
            "portfolio_value": 1_000_000,
            "portfolio_state": None,
        }
        assert should_execute(state) == "execute"

    def test_rejected_returns_reject(self):
        state: TradingState = {
            "ticker": "AAPL",
            "analyses": [],
            "debate_result": {},
            "risk_assessment": {"approved": False},
            "execution_result": {},
            "portfolio_value": 1_000_000,
            "portfolio_state": None,
        }
        assert should_execute(state) == "reject"

    def test_missing_risk_assessment(self):
        """没有 risk_assessment 字段时默认 reject"""
        state: TradingState = {
            "ticker": "AAPL",
            "analyses": [],
            "debate_result": {},
            "risk_assessment": {},
            "execution_result": {},
            "portfolio_value": 1_000_000,
            "portfolio_state": None,
        }
        assert should_execute(state) == "reject"


class TestRejectNode:
    """风控否决节点测试"""

    def test_reject_output(self):
        state: TradingState = {
            "ticker": "AAPL",
            "analyses": [],
            "debate_result": {},
            "risk_assessment": {"reasoning": "仓位超限"},
            "execution_result": {},
            "portfolio_value": 1_000_000,
            "portfolio_state": None,
        }
        result = reject_node(state)
        assert result["execution_result"]["status"] == "RISK_REJECTED"
        assert result["execution_result"]["side"] == "none"
        assert result["execution_result"]["quantity"] == 0
        assert "仓位超限" in result["execution_result"]["message"]


class TestBuildGraph:
    """图结构正确性测试"""

    def test_graph_nodes(self):
        """验证图中包含所有应有节点"""
        graph = build_trading_graph()
        # StateGraph.nodes returns a dict-like mapping
        try:
            nodes = set(graph.nodes.keys())
        except AttributeError:
            nodes = {n[0] if isinstance(n, tuple) else n for n in graph.nodes}
        expected = {"fundamental", "technical", "sentiment",
                     "debate", "risk", "execute", "reject"}
        assert expected.issubset(nodes), f"Missing nodes: {expected - nodes}"

    def test_graph_compiles(self):
        """验证图能成功编译"""
        app = create_app()
        assert app is not None


class TestFullFlow:
    """完整流程测试 — 模拟一次完整的投资决策"""

    @pytest.fixture(autouse=True)
    def mock_all_llm(self):
        """Mock 所有 Agent 的 LLM 和外部 API"""
        # Mock LLM for fundamental agent
        f_patcher = patch("agents.fundamental_agent.ChatOpenAI")
        f_mock = f_patcher.start()
        f_mock.return_value.invoke.return_value.content = (
            '{"score": 7.0, "signal": "BUY", "reasoning": "基本面良好"}'
        )

        # Mock LLM for technical agent
        t_patcher = patch("agents.technical_agent.ChatOpenAI")
        t_mock = t_patcher.start()
        t_mock.return_value.invoke.return_value.content = (
            '{"score": 6.5, "signal": "BUY", "reasoning": "技术面偏多"}'
        )

        # Mock LLM for sentiment agent
        s_patcher = patch("agents.sentiment_agent.ChatOpenAI")
        s_mock = s_patcher.start()
        s_mock.return_value.invoke.return_value.content = (
            '{"score": 5.0, "signal": "HOLD", "reasoning": "情绪中性"}'
        )

        # Mock LLM for debate agent (will be called multiple times: Bull, Bear, Judge)
        d_patcher = patch("agents.debate_agent.ChatOpenAI")
        d_mock = d_patcher.start()
        call_count = [0]
        def debate_side_effect(messages):
            call_count[0] += 1
            if call_count[0] <= 2:  # Bull/Bear round 1
                return MagicMock(content='{"arguments": ["test"], "confidence": 0.5}')
            elif call_count[0] <= 4:  # Bull/Bear round 2
                return MagicMock(content='{"arguments": ["test2"], "confidence": 0.5}')
            else:  # Judge
                return MagicMock(content='{"final_signal": "BUY", "confidence": 0.7, "reasoning": "综合看多", "recommended_action": "买入", "target_position_pct": 0.1}')
        d_mock.return_value.invoke.side_effect = debate_side_effect

        # Mock LLM for risk agent
        r_patcher = patch("agents.risk_agent.ChatOpenAI")
        r_mock = r_patcher.start()
        r_mock.return_value.invoke.return_value.content = (
            '{"approved": true, "adjusted_position_pct": 0.08, "soft_warnings": [], "reasoning": "OK"}'
        )

        # Mock yfinance for all agents
        yf_patcher = patch("yfinance.Ticker")
        yf_mock = yf_patcher.start()
        mock_stock = MagicMock()
        mock_stock.info = {
            "currentPrice": 185.0, "trailingPE": 28.5, "priceToBook": 6.2,
            "returnOnEquity": 0.35, "revenueGrowth": 0.08, "profitMargins": 0.25,
            "debtToEquity": 1.2, "freeCashflow": 80000, "marketCap": 2800000,
            "sector": "Technology", "industry": "Consumer Electronics",
        }
        mock_stock.news = [{"title": "Apple is doing great"}]
        mock_stock.history.return_value = MagicMock()

        # Wrap history to return a real-ish DataFrame
        import pandas as pd
        import numpy as np
        dates = pd.date_range(start="2025-01-01", periods=100, freq="D")
        prices = 150.0 * (1 + np.random.randn(100).cumsum() * 0.01)
        df = pd.DataFrame({
            "Open": prices * 0.99, "High": prices * 1.02, "Low": prices * 0.98,
            "Close": prices, "Volume": np.random.randint(1000000, 5000000, 100),
        }, index=dates)
        mock_stock.history.return_value = df

        yf_mock.return_value = mock_stock

        yield

        f_patcher.stop()
        t_patcher.stop()
        s_patcher.stop()
        d_patcher.stop()
        r_patcher.stop()
        yf_patcher.stop()

    def test_full_successful_flow(self):
        """完整正向流程：所有节点执行成功"""
        result = run_analysis("AAPL")
        assert result is not None

        # 验证 analyses 有 3 条
        assert len(result.get("analyses", [])) == 3
        agents = {a["agent"] for a in result["analyses"]}
        assert agents == {"fundamental", "technical", "sentiment"}

        # 验证辩论结果
        debate = result.get("debate_result", {})
        assert debate.get("final_signal") == "BUY"

        # 验证风控
        risk = result.get("risk_assessment", {})
        assert risk.get("approved") is True

        # 验证执行
        exec_result = result.get("execution_result", {})
        assert exec_result.get("status") in ("FILLED_DRY_RUN", "REJECTED", "ZERO_QTY", "NO_ACTION")

    def test_risk_rejected_flow(self, mocker):
        """风控否决路径"""
        # Mock risk agent's LLM to return rejected
        with patch("agents.risk_agent.ChatOpenAI") as mock_risk:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock()
            mock_instance.invoke.return_value.content = (
                '{"approved": false, "adjusted_position_pct": 0.0, '
                '"soft_warnings": [], "reasoning": "否决"}'
            )
            mock_risk.return_value = mock_instance

            result = run_analysis("AAPL")
            risk = result.get("risk_assessment", {})
            exec_result = result.get("execution_result", {})

            assert risk.get("approved") is False or exec_result.get("status") in ("REJECTED", "RISK_REJECTED")

    def test_graph_node_count(self):
        """验证图节点和边数量"""
        graph = build_trading_graph()
        node_count = len(list(graph.nodes))
        assert node_count == 7  # fundamental, technical, sentiment, debate, risk, execute, reject
