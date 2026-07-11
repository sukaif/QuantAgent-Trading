"""
技术面 Agent 测试

测试内容：
1. analyze() 正向流程 — 成功计算技术指标并输出信号
2. analyze() LLM 解析失败降级
3. fetch_and_compute() 指标计算完整性
4. run() 输出格式验证
5. 空数据边界处理
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from agents.technical_agent import TechnicalAgent, TechnicalAnalysis


class TestTechnicalAnalysis:
    """TechnicalAnalysis dataclass 测试"""

    def test_default_values(self):
        analysis = TechnicalAnalysis(ticker="AAPL", current_price=0,
            macd=None, macd_signal=None, macd_histogram=None, rsi=None,
            bb_upper=None, bb_middle=None, bb_lower=None, sma_20=None, sma_50=None)
        assert analysis.ticker == "AAPL"
        assert analysis.score == 0.0
        assert analysis.signal == "HOLD"


class TestTechnicalAgentAnalyze:
    """TechnicalAgent.analyze() 方法测试"""

    def _make_mock_history(self, n_days: int = 100, start_price: float = 150.0) -> pd.DataFrame:
        """生成模拟 K 线数据"""
        import numpy as np
        np.random.seed(42)
        dates = pd.date_range(start="2025-01-01", periods=n_days, freq="D")
        prices = start_price * (1 + np.random.randn(n_days).cumsum() * 0.01)
        volumes = np.random.randint(1000000, 5000000, n_days)

        df = pd.DataFrame({
            "Open": prices * 0.99,
            "High": prices * 1.02,
            "Low": prices * 0.98,
            "Close": prices,
            "Volume": volumes,
        }, index=dates)

        # 添加技术指标列（mock 计算的简化版）
        df["MACD_12_26_9"] = 0.5
        df["MACDs_12_26_9"] = 0.3
        df["MACDh_12_26_9"] = 0.2
        df["RSI_14"] = 55.0
        df["BBU_5_2.0"] = df["Close"] * 1.1
        df["BBM_5_2.0"] = df["Close"]
        df["BBL_5_2.0"] = df["Close"] * 0.9
        df["SMA_20"] = df["Close"] * 0.98
        df["SMA_50"] = df["Close"] * 0.95
        return df

    def test_analyze_success(self, mocker):
        """正向测试：技术指标 + LLM 完整流程"""
        mock_llm = mocker.patch("agents.technical_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "score": 7.0,
            "signal": "BUY",
            "reasoning": "MACD金叉，RSI中性，布林带多头排列"
        }"""

        mock_df = self._make_mock_history()
        mocker.patch.object(TechnicalAgent, "fetch_and_compute",
                            return_value={
                                "current_price": float(mock_df.iloc[-1]["Close"]),
                                "macd": 0.5,
                                "macd_signal": 0.3,
                                "macd_histogram": 0.2,
                                "rsi": 55.0,
                                "bb_upper": float(mock_df.iloc[-1]["Close"] * 1.1),
                                "bb_middle": float(mock_df.iloc[-1]["Close"]),
                                "bb_lower": float(mock_df.iloc[-1]["Close"] * 0.9),
                                "sma_20": float(mock_df.iloc[-1]["Close"] * 0.98),
                                "sma_50": float(mock_df.iloc[-1]["Close"] * 0.95),
                                "volume_trend": "NORMAL",
                                "price_change_5d": 0.02,
                            })

        agent = TechnicalAgent()
        result = agent.analyze("AAPL")

        assert result.signal == "BUY"
        assert result.score == 7.0
        assert result.rsi == 55.0
        assert result.current_price > 0

    def test_analyze_llm_failure(self, mocker):
        """异常测试：LLM 解析失败降级"""
        mock_llm = mocker.patch("agents.technical_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = "解析错误"

        mocker.patch.object(TechnicalAgent, "fetch_and_compute",
                            return_value={
                                "current_price": 150.0,
                                "macd": 0.3, "macd_signal": 0.4, "macd_histogram": -0.1,
                                "rsi": 45.0,
                                "bb_upper": 165.0, "bb_middle": 150.0, "bb_lower": 135.0,
                                "sma_20": 148.0, "sma_50": 145.0,
                                "volume_trend": "NORMAL", "price_change_5d": 0.01,
                            })

        agent = TechnicalAgent()
        result = agent.analyze("AAPL")

        assert result.signal == "HOLD"
        assert result.score == 5.0
        assert "解析失败" in result.reasoning

    def test_analyze_empty_data(self, mocker):
        """边界测试：无数据返回"""
        mocker.patch.object(TechnicalAgent, "fetch_and_compute", return_value={})

        agent = TechnicalAgent()
        result = agent.analyze("INVALID")

        assert result.signal == "HOLD"
        assert result.current_price == 0
        assert result.rsi is None

    def test_fetch_and_compute_technical_indicators(self, mocker):
        """验证 fetch_and_compute 返回字段完整性"""
        mock_stock = MagicMock()
        mock_df = self._make_mock_history()
        mock_stock.history.return_value = mock_df
        mocker.patch("agents.technical_agent.yf.Ticker", return_value=mock_stock)

        # Mock pandas_ta functions
        mocker.patch("pandas_ta.macd", return_value=None)
        mocker.patch("pandas_ta.rsi", return_value=None)
        mocker.patch("pandas_ta.bbands", return_value=None)
        mocker.patch("pandas_ta.sma", return_value=None)

        agent = TechnicalAgent()
        result = agent.fetch_and_compute("AAPL")

        assert "current_price" in result
        assert "rsi" in result
        assert "macd" in result
        assert "volume_trend" in result
        assert "price_change_5d" in result

    def test_volume_trend_high(self, mocker):
        """验证放量识别逻辑"""
        mock_stock = MagicMock()
        df = self._make_mock_history()
        # 最后一天放量
        df.iloc[-1, df.columns.get_loc("Volume")] = 10_000_000
        mock_stock.history.return_value = df
        mocker.patch("agents.technical_agent.yf.Ticker", return_value=mock_stock)
        mocker.patch("pandas_ta.macd", return_value=None)
        mocker.patch("pandas_ta.rsi", return_value=None)
        mocker.patch("pandas_ta.bbands", return_value=None)
        mocker.patch("pandas_ta.sma", return_value=None)

        agent = TechnicalAgent()
        result = agent.fetch_and_compute("AAPL")
        assert result["volume_trend"] == "HIGH"


class TestTechnicalAgentRun:
    """TechnicalAgent.run() 测试"""

    def test_run_output_format(self, mocker):
        mock_llm = mocker.patch("agents.technical_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "score": 6.0, "signal": "HOLD", "reasoning": "震荡"
        }"""
        mocker.patch.object(TechnicalAgent, "fetch_and_compute",
                            return_value={
                                "current_price": 150.0, "macd": 0.1, "macd_signal": 0.2,
                                "macd_histogram": -0.1, "rsi": 50.0,
                                "bb_upper": 160.0, "bb_middle": 150.0, "bb_lower": 140.0,
                                "sma_20": 149.0, "sma_50": 148.0,
                                "volume_trend": "NORMAL", "price_change_5d": 0.0,
                            })

        agent = TechnicalAgent()
        result = agent.run({"ticker": "AAPL"})

        assert "analyses" in result
        assert result["analyses"][0]["agent"] == "technical"
        assert "data" in result["analyses"][0]
        assert result["analyses"][0]["data"]["current_price"] == 150.0

    def test_run_missing_ticker(self):
        agent = TechnicalAgent()
        with pytest.raises(KeyError):
            agent.run({})
