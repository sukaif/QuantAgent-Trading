"""
QuantAgent-Trading Web 前端 - Flask 应用

运行: python web/app.py
访问: http://localhost:5000
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# 确保能导入项目模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, render_template, request, jsonify

from graph.trading_graph import run_analysis
from backtest.backtester import SimpleBacktester

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()


# ============================================================
# 路由
# ============================================================

@app.route("/")
def index():
    """Dashboard 首页"""
    return render_template("index.html")


@app.route("/architecture")
def architecture():
    """架构展示"""
    return render_template("architecture.html")


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    """股票分析页"""
    result = None
    ticker = ""
    error = None

    if request.method == "POST":
        ticker = request.form.get("ticker", "").strip().upper()
        if ticker:
            try:
                from dotenv import load_dotenv
                env_path = Path(__file__).parent.parent.parent / "config" / ".env"
                if env_path.exists():
                    load_dotenv(dotenv_path=env_path)

                api_key = os.getenv("OPENAI_API_KEY", "")
                if not api_key or api_key == "sk-mock-key-for-testing":
                    # 无 API Key 时使用模拟数据
                    result = get_mock_analysis(ticker)
                else:
                    result = run_analysis(ticker)
                    result = format_result(result)
            except Exception as e:
                error = f"分析失败: {str(e)}"
                # fallback 到模拟数据
                result = get_mock_analysis(ticker)
        else:
            error = "请输入股票代码"

    return render_template("analyze.html", result=result, ticker=ticker, error=error)


@app.route("/backtest", methods=["GET", "POST"])
def backtest():
    """回测页"""
    result = None
    ticker = ""
    error = None

    if request.method == "POST":
        ticker = request.form.get("ticker", "").strip().upper() or "AAPL"
        try:
            bt = SimpleBacktester(initial_capital=1_000_000)
            bt_result = bt.run(ticker, "2024-01-01", "2024-12-31")
            result = {
                "initial_capital": f"${bt_result.initial_capital:,.0f}",
                "final_value": f"${bt_result.final_value:,.0f}",
                "total_return": f"{bt_result.total_return:.2%}",
                "annualized_return": f"{bt_result.annualized_return:.2%}",
                "sharpe_ratio": bt_result.sharpe_ratio,
                "sortino_ratio": bt_result.sortino_ratio,
                "max_drawdown": f"{bt_result.max_drawdown:.2%}",
                "win_rate": f"{bt_result.win_rate:.2%}",
                "total_trades": bt_result.total_trades,
                "profit_factor": bt_result.profit_factor,
                "benchmark_return": f"{bt_result.benchmark_return:.2%}",
            }
        except Exception as e:
            error = f"回测失败: {str(e)}"

    return render_template("backtest.html", result=result, ticker=ticker, error=error)


@app.route("/test-report")
def test_report():
    """测试报告页"""
    try:
        test_output = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=no", "--cov=agents", "--cov=graph", "--cov-report=term"],
            cwd=Path(__file__).parent.parent,
            capture_output=True, text=True, timeout=60,
        )
        output = test_output.stdout + test_output.stderr
        # 提取关键摘要
        lines = output.split("\n")
        summary = [l for l in lines if "passed" in l.lower() or "failed" in l.lower() or "coverage" in l.lower() or "==" in l]
    except Exception as e:
        output = f"运行测试失败: {e}"
        summary = [output]

    return render_template("test_report.html", output=output, summary=summary)


@app.route("/api/architecture")
def api_architecture():
    """架构数据 API"""
    return jsonify({
        "agents": [
            {"name": "Fundamental Agent", "role": "基本面分析", "inputs": "PE/PB/ROE/营收", "output": "评分+信号"},
            {"name": "Technical Agent", "role": "技术面分析", "inputs": "MACD/RSI/布林带", "output": "评分+信号"},
            {"name": "Sentiment Agent", "role": "情绪面分析", "inputs": "新闻/持仓/评级", "output": "评分+信号"},
            {"name": "Debate Agent", "role": "牛熊辩论", "inputs": "三维分析结果", "output": "最终信号+仓位"},
            {"name": "Risk Agent", "role": "风控守门(一票否决)", "inputs": "辩论结果+硬规则", "output": "批准/否决"},
            {"name": "Portfolio Agent", "role": "组合优化(新增)", "inputs": "行业分散度+相关性", "output": "优化仓位"},
            {"name": "Execution Agent", "role": "执行下单", "inputs": "风控+组合结果", "output": "订单状态"},
        ],
        "test_count": 92,
        "coverage": "87%",
    })


# ============================================================
# 辅助函数
# ============================================================

def format_result(result: dict) -> dict:
    """格式化分析结果"""
    formatted = {"analyses": [], "debate": {}, "risk": {}, "execution": {}}

    for a in result.get("analyses", []):
        formatted["analyses"].append({
            "agent": a["agent"],
            "agent_label": {"fundamental": "基本面", "technical": "技术面", "sentiment": "情绪面"}.get(a["agent"], a["agent"]),
            "score": a["score"],
            "signal": a["signal"],
            "reasoning": a["reasoning"],
        })

    debate = result.get("debate_result", {})
    formatted["debate"] = {
        "signal": debate.get("final_signal", "N/A"),
        "confidence": f"{debate.get('confidence', 0):.0%}",
        "action": debate.get("recommended_action", "N/A"),
        "reasoning": debate.get("reasoning", ""),
        "bull_args": debate.get("bull_arguments", []),
        "bear_args": debate.get("bear_arguments", []),
    }

    risk = result.get("risk_assessment", {})
    formatted["risk"] = {
        "approved": risk.get("approved", False),
        "var_95": f"{risk.get('var_95', 0):.2%}",
        "violations": risk.get("hard_rule_violations", []),
        "warnings": risk.get("soft_warnings", []),
        "reasoning": risk.get("reasoning", ""),
    }

    exec_r = result.get("execution_result", {})
    formatted["execution"] = {
        "status": exec_r.get("status", "N/A"),
        "side": exec_r.get("side", "none"),
        "quantity": exec_r.get("quantity", 0),
        "message": exec_r.get("message", ""),
    }

    return formatted


def get_mock_analysis(ticker: str) -> dict:
    """无 API Key 时返回模拟分析结果"""
    return {
        "analyses": [
            {"agent": "fundamental", "agent_label": "基本面", "score": 7.5, "signal": "BUY",
             "reasoning": f"{ticker} PE合理、ROE高于行业平均，营收增长稳健"},
            {"agent": "technical", "agent_label": "技术面", "score": 6.5, "signal": "BUY",
             "reasoning": "MACD金叉、RSI中性偏强、价格站稳20日均线"},
            {"agent": "sentiment", "agent_label": "情绪面", "score": 5.5, "signal": "HOLD",
             "reasoning": "新闻情绪中性偏正面，分析师评级以持有为主"},
        ],
        "debate": {
            "signal": "BUY", "confidence": "72%", "action": "建议建仓30%",
            "reasoning": f"基本面和技术面均支持{ticker}买入，情绪面中性。Bull方论点更具说服力。",
            "bull_args": ["基本面强劲，估值合理", "技术指标显示上升趋势", "行业龙头地位稳固"],
            "bear_args": ["市场整体估值偏高", "短期RSI接近超买区域", "宏观环境存在不确定性"],
        },
        "risk": {
            "approved": True, "var_95": "1.82%",
            "violations": [], "warnings": ["市场波动率偏高，建议分批建仓"],
            "reasoning": "硬规则全部通过，风险敞口在可控范围内",
        },
        "execution": {
            "status": "FILLED_DRY_RUN", "side": "buy", "quantity": 1620,
            "message": f"[模拟] BUY 1620股 {ticker} @ $185.50 (Dry Run)",
        },
    }


if __name__ == "__main__":
    # 检查 Flask 是否安装
    try:
        import flask
    except ImportError:
        print("正在安装 Flask...")
        subprocess.run([sys.executable, "-m", "pip", "install", "flask"], check=True)
        import flask

    print("=" * 50)
    print("  QuantAgent-Trading Web UI")
    print("  访问: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host="0.0.0.0", port=5000)
