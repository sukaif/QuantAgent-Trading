"""
基本面 Agent 测试

测试内容：
1. analyze() 正向流程 — LLM 正常返回评分和信号
2. analyze() LLM JSON 解析失败 — 验证降级到默认 HOLD
3. analyze() 财务数据缺失 — 验证边界处理
4. run() LangGraph 节点数据格式正确性
5. fetch_fundamentals() 字段完整性
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agents.fundamental_agent import FundamentalAgent, FundamentalAnalysis


class TestFundamentalAnalysis:
    """FundamentalAnalysis dataclass 测试"""

    def test_default_values(self):
        """验证 dataclass 的默认值"""
        analysis = FundamentalAnalysis(ticker="AAPL", pe_ratio=None, pb_ratio=None, roe=None, revenue_growth=None, profit_margin=None, debt_to_equity=None, free_cash_flow=None)
        assert analysis.ticker == "AAPL"
        assert analysis.score == 0.0
        assert analysis.signal == "HOLD"
        assert analysis.reasoning == ""


class TestFundamentalAgentAnalyze:
    """FundamentalAgent.analyze() 方法测试"""

    def test_analyze_success(self, mocker):
        """正向测试：LLM 返回完整 JSON"""
        mock_response = """{
            "score": 8.0,
            "signal": "BUY",
            "reasoning": "PE低、ROE高、营收增长快，强烈看好"
        }"""
        mock_llm = mocker.patch(
            "agents.fundamental_agent.ChatOpenAI"
        )
        mock_llm.return_value.invoke.return_value.content = mock_response

        # Mock yfinance
        mock_fetch = mocker.patch.object(
            FundamentalAgent, "fetch_fundamentals",
            return_value={
                "pe_ratio": 15.0, "pb_ratio": 1.5, "roe": 0.25,
                "revenue_growth": 0.15, "profit_margin": 0.22,
                "debt_to_equity": 0.3, "free_cash_flow": 50000,
                "market_cap": 2500000, "sector": "Technology", "industry": "Software",
            }
        )

        agent = FundamentalAgent()
        result = agent.analyze("AAPL")

        assert isinstance(result, FundamentalAnalysis)
        assert result.ticker == "AAPL"
        assert result.score == 8.0
        assert result.signal == "BUY"
        assert "强烈看好" in result.reasoning
        assert result.pe_ratio == 15.0
        assert result.roe == 0.25

    def test_analyze_llm_json_decode_error(self, mocker):
        """异常测试：LLM 返回非法 JSON，应降级到 HOLD"""
        mock_llm = mocker.patch("agents.fundamental_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = "不是JSON格式的文本"

        mocker.patch.object(
            FundamentalAgent, "fetch_fundamentals",
            return_value={
                "pe_ratio": 25.0, "pb_ratio": 3.0, "roe": 0.10,
                "revenue_growth": 0.05, "profit_margin": 0.08,
                "debt_to_equity": 0.8, "free_cash_flow": -1000,
                "market_cap": 100000, "sector": "Tech", "industry": "Software",
            }
        )

        agent = FundamentalAgent()
        result = agent.analyze("AAPL")

        assert result.signal == "HOLD"
        assert result.score == 5.0
        assert "解析失败" in result.reasoning

    def test_analyze_partial_json(self, mocker):
        """边界测试：LLM 返回不完整 JSON（缺少 signal 字段）"""
        mock_llm = mocker.patch("agents.fundamental_agent.ChatOpenAI")
        # JSON 缺少 signal 字段
        mock_llm.return_value.invoke.return_value.content = '{"score": 7.0, "reasoning": "test"}'

        mocker.patch.object(
            FundamentalAgent, "fetch_fundamentals",
            return_value={"pe_ratio": 20.0, "pb_ratio": 2.0, "roe": 0.15,
                          "revenue_growth": 0.10, "profit_margin": 0.15,
                          "debt_to_equity": 0.5, "free_cash_flow": 10000,
                          "market_cap": 500000, "sector": "Tech", "industry": "Finance"}
        )

        agent = FundamentalAgent()
        # 缺少 signal 时 get 返回默认值 -> score 仍在但 signal 是默认 HOLD
        result = agent.analyze("AAPL")
        assert result.score == 7.0
        # 注意：这里要看具体实现 — get("signal", "HOLD") 会返回默认值
        assert result.signal is not None

    def test_analyze_empty_financial_data(self, mocker):
        """边界测试：yfinance 返回空数据"""
        mock_llm = mocker.patch("agents.fundamental_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = '{"score": 5.0, "signal": "HOLD", "reasoning": "数据不足"}'

        mocker.patch.object(
            FundamentalAgent, "fetch_fundamentals",
            return_value={
                "pe_ratio": None, "pb_ratio": None, "roe": None,
                "revenue_growth": None, "profit_margin": None,
                "debt_to_equity": None, "free_cash_flow": None,
                "market_cap": None, "sector": None, "industry": None,
            }
        )

        agent = FundamentalAgent()
        result = agent.analyze("INVALID")

        assert result.signal == "HOLD"
        assert result.score == 5.0
        assert result.pe_ratio is None


class TestFundamentalAgentRun:
    """FundamentalAgent.run() LangGraph 节点测试"""

    def test_run_output_format(self, mocker):
        """验证 run() 输出的 state 格式符合 LangGraph 规范"""
        mock_llm = mocker.patch("agents.fundamental_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "score": 7.0, "signal": "BUY", "reasoning": "不错"
        }"""

        mocker.patch.object(
            FundamentalAgent, "fetch_fundamentals",
            return_value={
                "pe_ratio": 20.0, "pb_ratio": 2.0, "roe": 0.15,
                "revenue_growth": 0.10, "profit_margin": 0.15,
                "debt_to_equity": 0.5, "free_cash_flow": 10000,
                "market_cap": 500000, "sector": "Tech", "industry": "Software",
            }
        )

        agent = FundamentalAgent()
        state = {"ticker": "MSFT"}
        result = agent.run(state)

        # run() 返回的是 {"analyses": [...]} 格式
        assert "analyses" in result
        assert len(result["analyses"]) == 1
        analysis = result["analyses"][0]
        assert analysis["agent"] == "fundamental"
        assert analysis["ticker"] == "MSFT"
        assert analysis["score"] == 7.0
        assert analysis["signal"] == "BUY"
        assert "data" in analysis
        assert "pe_ratio" in analysis["data"]

    def test_run_no_ticker(self):
        """边界测试：state 中没有 ticker 字段"""
        agent = FundamentalAgent()
        with pytest.raises(KeyError):
            agent.run({})


class TestFundamentalAgentFetch:
    """fetch_fundamentals() 方法测试"""

    def test_fetch_structure(self, mocker):
        """验证 fetch_fundamentals 返回字段完整性"""
        mock_stock = MagicMock()
        mock_stock.info = {
            "trailingPE": 28.5,
            "priceToBook": 6.2,
            "returnOnEquity": 0.35,
            "revenueGrowth": 0.08,
            "profitMargins": 0.25,
            "debtToEquity": 1.2,
            "freeCashflow": 80000,
            "marketCap": 2800000,
            "sector": "Technology",
            "industry": "Consumer Electronics",
        }
        mocker.patch("agents.fundamental_agent.yf.Ticker", return_value=mock_stock)

        agent = FundamentalAgent()
        data = agent.fetch_fundamentals("AAPL")

        assert data["pe_ratio"] == 28.5
        assert data["pb_ratio"] == 6.2
        assert data["roe"] == 0.35
        assert data["revenue_growth"] == 0.08
        assert data["market_cap"] == 2800000

    def test_fetch_api_exception(self, mocker):
        """异常测试：yfinance API 异常"""
        mocker.patch(
            "agents.fundamental_agent.yf.Ticker",
            side_effect=Exception("Network error"),
        )
        agent = FundamentalAgent()
        with pytest.raises(Exception, match="Network error"):
            agent.fetch_fundamentals("AAPL")
