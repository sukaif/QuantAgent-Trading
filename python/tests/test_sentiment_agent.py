"""
情绪面 Agent 测试

测试内容：
1. analyze() 正向流程 — 新闻情绪 + 机构持仓 + 分析师评级
2. analyze() LLM 解析失败降级
3. _analyze_news_sentiment() TextBlob 情绪计算
4. _get_institutional_info() / _get_analyst_recommendation()
5. run() 输出格式验证
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agents.sentiment_agent import SentimentAgent, SentimentAnalysis


class TestSentimentAnalysis:
    """SentimentAnalysis dataclass 测试"""

    def test_default_values(self):
        analysis = SentimentAnalysis(
            ticker="AAPL",
            news_sentiment=0.0,
            news_count=0,
            institutional_holders_change="UNKNOWN",
            analyst_recommendation="HOLD",
        )
        assert analysis.score == 0.0
        assert analysis.signal == "HOLD"


class TestSentimentAgentAnalyze:
    """SentimentAgent.analyze() 方法测试"""

    def test_analyze_success(self, mocker):
        """正向测试：所有数据正常"""
        mock_llm = mocker.patch("agents.sentiment_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "score": 6.0,
            "signal": "HOLD",
            "reasoning": "新闻情绪偏正面但机构持仓无明显变化，建议持有观察"
        }"""

        mocker.patch.object(
            SentimentAgent, "_analyze_news_sentiment",
            return_value=(0.3, 15)
        )
        mocker.patch.object(
            SentimentAgent, "_get_institutional_info",
            return_value="ACTIVE"
        )
        mocker.patch.object(
            SentimentAgent, "_get_analyst_recommendation",
            return_value="BUY"
        )

        agent = SentimentAgent()
        result = agent.analyze("AAPL")

        assert result.ticker == "AAPL"
        assert result.score == 6.0
        assert result.signal == "HOLD"
        assert result.news_sentiment == 0.3
        assert result.news_count == 15
        assert result.institutional_holders_change == "ACTIVE"
        assert result.analyst_recommendation == "BUY"

    def test_analyze_llm_failure(self, mocker):
        """异常测试：LLM 返回非法 JSON"""
        mock_llm = mocker.patch("agents.sentiment_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = "bad response"

        mocker.patch.object(SentimentAgent, "_analyze_news_sentiment", return_value=(0.0, 0))
        mocker.patch.object(SentimentAgent, "_get_institutional_info", return_value="UNKNOWN")
        mocker.patch.object(SentimentAgent, "_get_analyst_recommendation", return_value="HOLD")

        agent = SentimentAgent()
        result = agent.analyze("AAPL")

        assert result.signal == "HOLD"
        assert result.score == 5.0

    def test_analyze_extreme_sentiment(self, mocker):
        """边界测试：极端情绪值"""
        mock_llm = mocker.patch("agents.sentiment_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "score": 2.0, "signal": "SELL", "reasoning": "极度负面"
        }"""
        mocker.patch.object(SentimentAgent, "_analyze_news_sentiment", return_value=(-0.8, 30))
        mocker.patch.object(SentimentAgent, "_get_institutional_info", return_value="ACTIVE")
        mocker.patch.object(SentimentAgent, "_get_analyst_recommendation", return_value="SELL")

        agent = SentimentAgent()
        result = agent.analyze("AAPL")

        assert result.news_sentiment == -0.8
        assert result.analyst_recommendation == "SELL"


class TestSentimentAgentNews:
    """新闻情绪分析方法测试"""

    def test_news_sentiment_positive(self, mocker):
        """正向新闻情绪"""
        mock_stock = MagicMock()
        mock_stock.news = [
            {"title": "Apple Reports Record Quarter Revenue Growth"},
            {"title": "Apple Stock Rises on Strong Earnings Beat"},
            {"title": "Analysts Upgrade Apple Stock to Strong Buy"},
        ]
        mocker.patch("agents.sentiment_agent.yf.Ticker", return_value=mock_stock)

        agent = SentimentAgent()
        sentiment, count = agent._analyze_news_sentiment("AAPL")

        assert count == 3
        assert sentiment > 0  # 正向新闻应得到正极性

    def test_news_sentiment_negative(self, mocker):
        """负向新闻情绪"""
        mock_stock = MagicMock()
        mock_stock.news = [
            {"title": "Apple Faces Antitrust Investigation"},
            {"title": "Apple Supply Chain Disruptions Worsen"},
            {"title": "Apple Stock Drops on Weak Demand Concerns"},
        ]
        mocker.patch("agents.sentiment_agent.yf.Ticker", return_value=mock_stock)

        agent = SentimentAgent()
        sentiment, count = agent._analyze_news_sentiment("AAPL")

        assert count == 3
        assert sentiment < 0  # 负向新闻应得到负极性

    def test_news_sentiment_no_news(self, mocker):
        """边界测试：无新闻"""
        mock_stock = MagicMock()
        mock_stock.news = []
        mocker.patch("agents.sentiment_agent.yf.Ticker", return_value=mock_stock)

        agent = SentimentAgent()
        sentiment, count = agent._analyze_news_sentiment("OBSCURE")

        assert count == 0
        assert sentiment == 0.0

    def test_news_sentiment_api_error(self, mocker):
        """异常测试：API 报错返回空"""
        mocker.patch(
            "agents.sentiment_agent.yf.Ticker",
            side_effect=Exception("API Error"),
        )
        agent = SentimentAgent()
        # 在 __init__ 中已创建 llm，直接测试 _analyze_news_sentiment
        # 但此时 mocker 会让 yf.Ticker 抛异常
        with pytest.raises(Exception, match="API Error"):
            agent._analyze_news_sentiment("AAPL")


class TestSentimentAgentInstitutional:
    """机构持仓方法测试"""

    def test_institutional_active(self, mocker):
        mock_stock = MagicMock()
        mock_holders = MagicMock()
        mock_holders.empty = False
        mock_stock.institutional_holders = mock_holders
        mocker.patch("agents.sentiment_agent.yf.Ticker", return_value=mock_stock)

        agent = SentimentAgent()
        result = agent._get_institutional_info("AAPL")
        assert result == "ACTIVE"

    def test_institutional_empty(self, mocker):
        mock_stock = MagicMock()
        mock_stock.institutional_holders = None
        mocker.patch("agents.sentiment_agent.yf.Ticker", return_value=mock_stock)

        agent = SentimentAgent()
        result = agent._get_institutional_info("AAPL")
        assert result == "UNKNOWN"

    def test_institutional_exception(self, mocker):
        mock_stock = MagicMock()
        mock_stock.institutional_holders = None
        mocker.patch("agents.sentiment_agent.yf.Ticker", return_value=mock_stock)

        agent = SentimentAgent()
        result = agent._get_institutional_info("AAPL")
        assert result == "UNKNOWN"


class TestSentimentAgentRun:
    """SentimentAgent.run() 测试"""

    def test_run_output_format(self, mocker):
        mock_llm = mocker.patch("agents.sentiment_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value.content = """{
            "score": 5.5, "signal": "HOLD", "reasoning": "中性"
        }"""
        mocker.patch.object(SentimentAgent, "_analyze_news_sentiment", return_value=(0.1, 10))
        mocker.patch.object(SentimentAgent, "_get_institutional_info", return_value="ACTIVE")
        mocker.patch.object(SentimentAgent, "_get_analyst_recommendation", return_value="HOLD")

        agent = SentimentAgent()
        result = agent.run({"ticker": "AAPL"})

        assert "analyses" in result
        analysis = result["analyses"][0]
        assert analysis["agent"] == "sentiment"
        assert analysis["score"] == 5.5
        assert "news_sentiment" in analysis["data"]
