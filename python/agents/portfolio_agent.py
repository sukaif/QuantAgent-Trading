"""
Portfolio Agent - 投资组合优化Agent (新增模块，个人定制)

职责：在交易决策执行前，从组合层面进行优化。
考虑现有持仓、行业分散度、相关性风险，给出最优仓位建议。

这是我为本项目新增的 Agent，用于展示组合层面的风控能力。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import CONFIG


@dataclass
class PortfolioOptimization:
    """组合优化结果"""
    ticker: str
    optimal_position_pct: float
    industry_exposure_pct: float
    correlation_risk: str
    diversification_score: float
    rebalance_suggested: bool
    reasoning: str


class PortfolioAgent:
    """
    组合优化Agent：检查现有持仓 → 计算行业集中度 → LLM优化建议 → 输出最优仓位

    面试亮点：
    - 这是独立于原项目6个Agent之外的"第7个Agent"，展示扩展能力
    - 组合优化是量化交易的进阶话题，体现金融知识深度
    - 与Risk Agent形成互补：Risk看单笔交易风险，Portfolio看组合整体风险
    """

    SYSTEM_PROMPT = """你是一位投资组合优化专家。你的任务是分析现有持仓和新交易建议，
    从组合层面给出优化建议。

    评分维度：
    1. 行业集中度：单行业占比>40%为过高(-2)，20-40%偏高(-1)，<20%合理(+1)
    2. 相关性风险：新标的与现有持仓的相关性
    3. 仓位再平衡：是否需要调整现有持仓来容纳新交易

    请输出JSON格式:
    {{
        "optimal_position_pct": <建议仓位，0-1>,
        "diversification_score": <1-10的分散度评分>,
        "correlation_risk": "<HIGH/MEDIUM/LOW>",
        "rebalance_suggested": <true/false>,
        "reasoning": "<100字以内的组合优化理由>"
    }}"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model,
            temperature=0.2,
            api_key=CONFIG.llm.api_key,
        )

    def calculate_industry_exposure(self, ticker: str) -> tuple[str, float]:
        """
        计算行业集中度。
        实际场景会拉取完整持仓，这里简化演示。
        """
        import yfinance as yf
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            sector = info.get("sector", "Unknown")
            return sector, 0.0
        except Exception:
            return "Unknown", 0.0

    def optimize(self, ticker: str, proposed_position: float,
                 existing_positions: list[dict] | None = None) -> PortfolioOptimization:
        """
        执行组合优化

        Args:
            ticker: 股票代码
            proposed_position: 建议仓位 (0-1)
            existing_positions: 现有持仓列表，每项包含 ticker, position_pct, sector

        Returns:
            PortfolioOptimization 优化结果
        """
        sector, _ = self.calculate_industry_exposure(ticker)
        existing = existing_positions or []

        # 计算行业集中度
        total_exposure = proposed_position
        same_sector_exposure = 0.0
        for pos in existing:
            total_exposure += pos.get("position_pct", 0)
            if pos.get("sector") == sector:
                same_sector_exposure += pos.get("position_pct", 0)

        industry_exposure = same_sector_exposure + proposed_position

        user_prompt = f"""请对以下组合进行优化分析：

        新交易标的: {ticker}
        所属行业: {sector}
        建议仓位: {proposed_position:.1%}
        现有持仓数量: {len(existing)} 个
        同行业总暴露: {industry_exposure:.1%}
        组合总暴露: {total_exposure:.1%}"""

        response = self.llm.invoke([
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])

        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "optimal_position_pct": proposed_position * 0.8,
                "diversification_score": 5.0,
                "correlation_risk": "MEDIUM",
                "rebalance_suggested": False,
                "reasoning": "LLM解析失败，保守维持80%建议仓位",
            }

        return PortfolioOptimization(
            ticker=ticker,
            optimal_position_pct=min(result.get("optimal_position_pct", proposed_position), 1.0),
            industry_exposure_pct=industry_exposure,
            correlation_risk=result.get("correlation_risk", "MEDIUM"),
            diversification_score=result.get("diversification_score", 5.0),
            rebalance_suggested=result.get("rebalance_suggested", False),
            reasoning=result.get("reasoning", ""),
        )

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """LangGraph 节点入口（可选扩展）"""
        ticker = state["ticker"]
        risk = state.get("risk_assessment", {})
        proposed_position = risk.get("adjusted_position_pct", 0.0)

        result = self.optimize(ticker, proposed_position)
        return {
            "portfolio_optimization": {
                "ticker": result.ticker,
                "optimal_position_pct": result.optimal_position_pct,
                "industry_exposure_pct": result.industry_exposure_pct,
                "correlation_risk": result.correlation_risk,
                "diversification_score": result.diversification_score,
                "rebalance_suggested": result.rebalance_suggested,
                "reasoning": result.reasoning,
            }
        }
