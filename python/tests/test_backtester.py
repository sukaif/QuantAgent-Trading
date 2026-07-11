"""
回测引擎测试
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import numpy as np
import pytest

from backtest.backtester import SimpleBacktester, BacktestResult, Trade


class TestBacktesterData:
    """回测数据获取测试"""

    def test_download_data(self, mocker):
        """验证 yfinance 数据下载"""
        mock_stock = MagicMock()
        dates = pd.date_range(start="2025-01-01", periods=100, freq="D")
        df = pd.DataFrame({
            "Open": np.random.randn(100) + 100,
            "High": np.random.randn(100) + 101,
            "Low": np.random.randn(100) + 99,
            "Close": np.random.randn(100) + 100,
            "Volume": np.random.randint(1_000_000, 5_000_000, 100),
        }, index=dates)
        mock_stock.history.return_value = df
        mocker.patch("backtest.backtester.yf.Ticker", return_value=mock_stock)

        bt = SimpleBacktester(initial_capital=1_000_000)
        result = bt.run("AAPL", "2025-01-01", "2025-04-01")

        assert isinstance(result, BacktestResult)
        assert isinstance(result.trades, list)
        assert result.initial_capital == 1_000_000

    def test_download_data_empty(self, mocker):
        """空数据边界测试"""
        mock_stock = MagicMock()
        mock_stock.history.return_value = pd.DataFrame()
        mocker.patch("backtest.backtester.yf.Ticker", return_value=mock_stock)

        bt = SimpleBacktester(initial_capital=1_000_000)
        with pytest.raises(ValueError, match="无法获取"):
            bt.run("INVALID", "2025-01-01", "2025-04-01")


class TestBacktesterSignal:
    """信号生成测试"""

    @pytest.fixture
    def bt_with_data(self, mocker):
        dates = pd.date_range(start="2025-01-01", periods=50, freq="D")
        prices = 100.0 * (1 + np.random.randn(50) * 0.02).cumprod()
        df = pd.DataFrame({
            "Open": prices * 0.99,
            "High": prices * 1.02,
            "Low": prices * 0.98,
            "Close": prices,
            "Volume": np.random.randint(1_000_000, 5_000_000, 50),
            "RSI_14": 50.0,
            "MACDh_12_26_9": 0.0,
        }, index=dates)

        mock_stock = MagicMock()
        mock_stock.history.return_value = df

        # Need to mock twice: once in run() for data download, once for benchmark
        mock_ticker = mocker.patch("backtest.backtester.yf.Ticker", return_value=mock_stock)

        return SimpleBacktester(initial_capital=1_000_000)

    def test_signal_generation_buy(self):
        """验证 BUY 信号条件"""
        bt = SimpleBacktester()

        data = pd.DataFrame({"RSI_14": [28.0], "MACDh_12_26_9": [0.1]})
        prev = pd.DataFrame({"RSI_14": [30.0], "MACDh_12_26_9": [-0.1]})
        indicators = pd.concat([prev, data], ignore_index=True)

        signal = bt._generate_signal(data.iloc[-1], indicators, 1)
        assert signal == "BUY"

    def test_signal_generation_sell(self):
        """验证 SELL 信号条件"""
        bt = SimpleBacktester()

        data = pd.DataFrame({"RSI_14": [72.0], "MACDh_12_26_9": [-0.1]})
        prev = pd.DataFrame({"RSI_14": [68.0], "MACDh_12_26_9": [0.1]})
        indicators = pd.concat([prev, data], ignore_index=True)

        signal = bt._generate_signal(data.iloc[-1], indicators, 1)
        assert signal == "SELL"

    def test_signal_generation_hold(self):
        """验证 HOLD 信号"""
        bt = SimpleBacktester()

        data = pd.DataFrame({"RSI_14": [50.0], "MACDh_12_26_9": [0.0]})
        prev = pd.DataFrame({"RSI_14": [50.0], "MACDh_12_26_9": [0.0]})
        indicators = pd.concat([prev, data], ignore_index=True)

        signal = bt._generate_signal(data.iloc[-1], indicators, 1)
        assert signal == "HOLD"

    def test_signal_na_values(self):
        """边界测试：缺失指标值应返回 HOLD"""
        bt = SimpleBacktester()

        data = pd.DataFrame({"RSI_14": [None], "MACDh_12_26_9": [None]})
        prev = pd.DataFrame({"RSI_14": [None], "MACDh_12_26_9": [None]})
        indicators = pd.concat([prev, data], ignore_index=True)

        signal = bt._generate_signal(data.iloc[-1], indicators, 1)
        assert signal == "HOLD"

    def test_signal_first_row(self):
        """边界测试：第一行数据无前值"""
        bt = SimpleBacktester()
        signal = bt._generate_signal(None, None, 0)
        assert signal == "HOLD"


class TestBacktestResult:
    """BacktestResult dataclass 测试"""

    def test_defaults(self):
        result = BacktestResult(
            initial_capital=1_000_000,
            final_value=1_100_000,
            total_return=0.1,
            annualized_return=0.15,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            max_drawdown=0.05,
            win_rate=0.6,
            total_trades=50,
            winning_trades=30,
            losing_trades=20,
            avg_win=5000.0,
            avg_loss=3000.0,
            profit_factor=2.5,
        )
        assert result.total_return == 0.1
        assert result.sharpe_ratio == 1.5


class TestTrade:
    def test_defaults(self):
        t = Trade("2025-01-01", "AAPL", "buy", 100, 150.0, 15000.0)
        assert t.side == "buy"
        assert t.signal_source == ""
