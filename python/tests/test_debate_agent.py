"""
辩论 Agent 测试 — 这是系统最核心的创新点

测试内容：
1. debate() 正向流程 — Bull → Bear → Judge 完整辩论
2. 辩论多轮机制（MAX_DEBATE_ROUNDS 控制）
3. LLM JSON 解析失败降级（Bull/Bear/Judge 三个节点各自独立降级）
4. _format_analyses() 格式化正确性
5. run() 输出格式完整性
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agents.debate_agent import DebateAgent, DebateResult, MAX_DEBATE_ROUNDS


class TestDebateResult:
    """DebateResult dataclass 测试"""

    def test_default_values(self):
        result = DebateResult(
            bull_arguments=[],
            bear_arguments=[],
            final_signal="HOLD",
            confidence=0.0,
            reasoning="",
            recommended_action="观望",
            target_position_pct=0.0,
        )
        assert result.final_signal == "HOLD"
        assert result.target_position_pct == 0.0


# 共享测试数据
SAMPLE_ANALYSES = [
    {"agent": "fundamental", "score": 8.0, "signal": "BUY",
     "reasoning": "基本面好", "data": {"pe_ratio": 20}},
    {"agent": "technical", "score": 7.0, "signal": "BUY",
     "reasoning": "技术面好", "data": {"rsi": 55}},
    {"agent": "sentiment", "score": 5.0, "signal": "HOLD",
     "reasoning": "情绪中性", "data": {"news_sentiment": 0.1}},
]


class TestDebateAgentDebate:
    """DebateAgent.debate() 完整流程测试"""

    def test_debate_full_flow(self, mocker):
        """正向测试：完整辩论流程（Bull → Bear → Judge）"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")

        def side_effect(messages):
            messages_text = str(messages)
            if "Bull" in messages_text and "裁判" not in messages_text:
                return MagicMock(content='{"arguments": ["基本面好", "技术面金叉"], "confidence": 0.8}')
            elif "Bear" in messages_text and "裁判" not in messages_text:
                return MagicMock(content='{"arguments": ["估值高", "RSI接近超买"], "confidence": 0.6}')
            else:
                return MagicMock(content='{"final_signal": "BUY", "confidence": 0.7, '
                                         '"reasoning": "综合看多", '
                                         '"recommended_action": "建仓30%", '
                                         '"target_position_pct": 0.3}')

        mock_llm.return_value.invoke.side_effect = side_effect

        agent = DebateAgent()
        result = agent.debate(SAMPLE_ANALYSES)

        assert isinstance(result, DebateResult)
        assert result.final_signal == "BUY"
        assert result.confidence == 0.7
        assert result.target_position_pct == 0.3
        assert len(result.bull_arguments) > 0
        assert len(result.bear_arguments) > 0

    def test_debate_judge_hold_signal(self, mocker):
        """Judge 裁决返回 HOLD"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")

        def side_effect(messages):
            messages_text = str(messages)
            if "Bull" in str(messages_text) and "裁判" not in str(messages_text):
                return MagicMock(content='{"arguments": ["数据一般"], "confidence": 0.5}')
            elif "Bear" in str(messages_text) and "裁判" not in str(messages_text):
                return MagicMock(content='{"arguments": ["风险较大"], "confidence": 0.7}')
            else:
                return MagicMock(content='{"final_signal": "HOLD", "confidence": 0.5, '
                                         '"reasoning": "多空均衡", '
                                         '"recommended_action": "观望", '
                                         '"target_position_pct": 0.0}')

        mock_llm.return_value.invoke.side_effect = side_effect

        agent = DebateAgent()
        result = agent.debate(SAMPLE_ANALYSES)

        assert result.final_signal == "HOLD"
        assert result.target_position_pct == 0.0

    def test_debate_bear_wins(self, mocker):
        """Bear 辩论占优 → SELL"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")

        def side_effect(messages):
            msgs = str(messages)
            if "Bull" in msgs and "裁判" not in msgs:
                return MagicMock(content='{"arguments": ["少量正面因素"], "confidence": 0.3}')
            elif "Bear" in msgs and "裁判" not in msgs:
                return MagicMock(content='{"arguments": ["基本面恶化", "技术面破位", "情绪恐慌"], "confidence": 0.9}')
            else:
                return MagicMock(content='{"final_signal": "SELL", "confidence": 0.8, '
                                         '"reasoning": "空方观点显著占优", '
                                         '"recommended_action": "清仓离场", '
                                         '"target_position_pct": 0.0}')

        mock_llm.return_value.invoke.side_effect = side_effect

        agent = DebateAgent()
        result = agent.debate(SAMPLE_ANALYSES)

        assert result.final_signal == "SELL"
        assert result.target_position_pct == 0.0

    def test_debate_max_rounds_executed(self, mocker):
        """验证 MAX_DEBATE_ROUNDS 被正确遵守"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value = MagicMock(
            content='{"arguments": ["test"], "confidence": 0.5}'
        )

        agent = DebateAgent()
        # Judge 也 mock
        judge_mock = MagicMock(
            content='{"final_signal": "HOLD", "confidence": 0.5, "reasoning": "x", '
                     '"recommended_action": "y", "target_position_pct": 0.0}'
        )
        # 将第四个调用（index 3）改为 Judge
        original_side_effect = [
            MagicMock(content='{"arguments": ["b1"], "confidence": 0.5}'),  # Bull round 1
            MagicMock(content='{"arguments": ["b2"], "confidence": 0.5}'),  # Bear round 1
            MagicMock(content='{"arguments": ["b3"], "confidence": 0.5}'),  # Bull round 2
            MagicMock(content='{"arguments": ["b4"], "confidence": 0.5}'),  # Bear round 2
            judge_mock,  # Judge
        ]
        mock_llm.return_value.invoke.side_effect = original_side_effect

        agent.debate(SAMPLE_ANALYSES)

        # 调用次数 = 2轮辩论(4次) + 1次Judge = 5
        assert mock_llm.return_value.invoke.call_count == 2 * MAX_DEBATE_ROUNDS + 1

    def test_debate_bull_json_failure(self, mocker):
        """Bull 返回非法 JSON → 降级到默认参数"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")

        call_count = [0]
        def side_effect(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                # Bull 返回无效 JSON
                return MagicMock(content="not json")
            elif call_count[0] in (2, 4):
                return MagicMock(content='{"arguments": ["风险"], "confidence": 0.6}')
            elif call_count[0] in (3,):
                return MagicMock(content='{"arguments": ["机会"], "confidence": 0.5}')
            else:
                return MagicMock(content='{"final_signal": "HOLD", "confidence": 0.5, '
                                         '"reasoning": "x", "recommended_action": "y", '
                                         '"target_position_pct": 0.0}')

        mock_llm.return_value.invoke.side_effect = side_effect

        agent = DebateAgent()
        result = agent.debate(SAMPLE_ANALYSES)

        # Bull 解析失败应用了默认参数
        assert result.final_signal is not None
        # 至少有一个默认论据存在
        assert len(result.bull_arguments) > 0

    def test_debate_all_json_failure(self, mocker):
        """所有 LLM 调用都返回非法 JSON → 完全降级"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value = MagicMock(content="invalid json")

        agent = DebateAgent()
        result = agent.debate(SAMPLE_ANALYSES)

        # Judge 降级到默认 HOLD
        assert result.final_signal == "HOLD"
        assert result.confidence == 0.3
        assert result.target_position_pct == 0.0
        assert "解析失败" in result.reasoning


class TestDebateAgentRun:
    """DebateAgent.run() 测试"""

    def test_run_output_format(self, mocker):
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")

        def side_effect(messages):
            msgs = str(messages)
            if "Bull" in msgs and "裁判" not in msgs:
                return MagicMock(content='{"arguments": ["好"], "confidence": 0.7}')
            elif "Bear" in msgs and "裁判" not in msgs:
                return MagicMock(content='{"arguments": ["差"], "confidence": 0.5}')
            else:
                return MagicMock(content='{"final_signal": "BUY", "confidence": 0.6, '
                                         '"reasoning": "综合判断", "recommended_action": "买入", '
                                         '"target_position_pct": 0.2}')

        mock_llm.return_value.invoke.side_effect = side_effect

        agent = DebateAgent()
        result = agent.run({"analyses": SAMPLE_ANALYSES})

        assert "debate_result" in result
        debate = result["debate_result"]
        assert debate["final_signal"] == "BUY"
        assert "bull_arguments" in debate
        assert "bear_arguments" in debate
        assert "target_position_pct" in debate

    def test_run_empty_analyses(self, mocker):
        """边界测试：空 analyses"""
        mock_llm = mocker.patch("agents.debate_agent.ChatOpenAI")
        mock_llm.return_value.invoke.return_value = MagicMock(
            content='{"arguments": ["无数据"], "confidence": 0.5}'
        )

        agent = DebateAgent()
        result = agent.run({"analyses": []})

        assert "debate_result" in result
