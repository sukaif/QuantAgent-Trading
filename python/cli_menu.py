#!/usr/bin/env python3
"""
BK05086 多Agent量化交易系统 - CLI 菜单 (个人定制版)

功能：
1. 单只股票分析
2. 投资组合分析
3. 运行完整测试套件
4. 查看上次分析结果
5. 回测策略
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

# 确保能导入项目模块
sys.path.insert(0, str(Path(__file__).parent))


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def print_header():
    print("=" * 60)
    print("  BK05086 多Agent量化交易决策系统 v2.0")
    print("  6-Agent协作 + 组合优化 + AI测试框架")
    print("=" * 60)


def print_menu():
    print("\n请选择操作:")
    print("  " + "-" * 40)
    print("  1. 📊 分析单只股票")
    print("  2. 📈 分析投资组合")
    print("  3. 🧪 运行测试套件")
    print("  4. 📋 查看上次分析结果")
    print("  5. 🔄 运行回测")
    print("  6. ❓ 查看 Agent 架构")
    print("  7. 🚪 退出")
    print("  " + "-" * 40)


def run_single_analysis():
    """分析单只股票"""
    from graph.trading_graph import run_analysis

    ticker = input("\n请输入股票代码 (如 AAPL, MSFT, 600519.SS): ").strip().upper() or "AAPL"
    print(f"\n⏳ 正在分析 {ticker}... (需要 LLM API Key)")

    try:
        result = run_analysis(ticker)

        print(f"\n{'=' * 50}")
        print(f"📊 {ticker} 分析结果")
        print(f"{'=' * 50}")

        for analysis in result.get("analyses", []):
            agent_name = {
                "fundamental": "基本面",
                "technical": "技术面",
                "sentiment": "情绪面",
            }.get(analysis["agent"], analysis["agent"])

            signal_icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}
            icon = signal_icon.get(analysis["signal"], "⚪")

            print(f"\n  {icon} [{agent_name}] 评分: {analysis['score']}/10")
            print(f"     信号: {analysis['signal']} | 理由: {analysis['reasoning']}")

        debate = result.get("debate_result", {})
        signal_icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}
        print(f"\n  🗣️ 辩论结论: {signal_icon.get(debate.get('final_signal', ''), '⚪')} {debate.get('final_signal', 'N/A')}")
        print(f"     置信度: {debate.get('confidence', 0):.0%}")
        print(f"     建议: {debate.get('recommended_action', 'N/A')}")

        risk = result.get("risk_assessment", {})
        risk_status = "✅ 通过" if risk.get("approved") else "❌ 否决"
        print(f"\n  🛡️ 风控: {risk_status}")
        if risk.get("hard_rule_violations"):
            print(f"     硬规则违规: {', '.join(risk['hard_rule_violations'])}")

        exec_res = result.get("execution_result", {})
        print(f"\n  💰 执行状态: {exec_res.get('status', 'N/A')}")
        print(f"     {exec_res.get('message', '')}")

        # 保存结果
        output_dir = Path(__file__).parent / "output"
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / f"analysis_{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  📁 结果已保存至: {output_file}")

    except Exception as e:
        print(f"\n❌ 分析出错: {e}")
        print("   提示: 请确保已配置有效的 LLM API Key (.env 文件)")


def run_portfolio_analysis():
    """分析投资组合"""
    tickers = input("\n请输入股票代码，用逗号分隔 (如 AAPL,MSFT,GOOG): ").strip().upper()
    if not tickers:
        print("未输入任何股票代码")
        return

    ticker_list = [t.strip() for t in tickers.split(",") if t.strip()]
    print(f"\n⏳ 正在分析组合: {', '.join(ticker_list)}")

    from graph.trading_graph import run_analysis

    results = {}
    for ticker in ticker_list:
        try:
            result = run_analysis(ticker)
            results[ticker] = result
            exec_res = result.get("execution_result", {})
            risk = result.get("risk_assessment", {})
            print(f"  {ticker}: {'✅' if risk.get('approved') else '❌'} {exec_res.get('status', 'N/A')}")
        except Exception as e:
            print(f"  {ticker}: ❌ 错误 - {e}")

    print(f"\n✅ 组合分析完成，分析了 {len(results)}/{len(ticker_list)} 只股票")


def run_tests():
    """运行测试套件"""
    print("\n⏳ 运行测试套件...\n")

    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short", "--cov=tests/"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )

    print(result.stdout)
    if result.stderr:
        print(result.stderr[-500:])


def show_last_result():
    """显示最近的分析结果"""
    output_dir = Path(__file__).parent / "output"
    if not output_dir.exists():
        print("\n📂 暂无分析结果")
        return

    files = sorted(output_dir.glob("analysis_*.json"), reverse=True)
    if not files:
        print("\n📂 暂无分析结果")
        return

    latest = files[0]
    print(f"\n📂 最新分析结果: {latest.name}")
    try:
        with open(latest, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str)[:1000])
    except Exception as e:
        print(f"❌ 读取失败: {e}")


def run_backtest():
    """运行回测"""
    ticker = input("\n请输入回测股票代码 (默认 AAPL): ").strip().upper() or "AAPL"
    print(f"\n⏳ 正在回测 {ticker}...")

    try:
        from backtest.backtester import SimpleBacktester
        bt = SimpleBacktester()
        data = bt.download_data()
        if data.empty:
            print(f"❌ 无法获取 {ticker} 的历史数据")
            return

        print(f"  数据量: {len(data)} 个交易日")
        signals = bt.generate_signals()
        portfolio = bt.run_backtest()
        metrics = bt.calculate_metrics()

        print(f"\n📊 回测结果:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    except Exception as e:
        print(f"❌ 回测失败: {e}")


def show_architecture():
    """显示 Agent 架构"""
    print(f"""
{'=' * 60}
  多Agent量化交易系统 - 架构图
{'=' * 60}

  输入: 股票代码 (如 AAPL)
      │
      ├── 🏢 基本面 Agent (PE/PB/ROE/营收增长)
      ├── 📈 技术面 Agent (MACD/RSI/布林带/均线)
      └── 🌐 情绪面 Agent (新闻NLP/机构持仓/分析师评级)
      │
      └── 🗣️ 辩论 Agent
          ├── 🐂 Bull (看多方)
          ├── 🐻 Bear (看空方)
          └── ⚖️ Judge (裁判)
      │
      └── 🛡️ 风控 Agent (一票否决权)
          ├── 硬规则 (仓位/回撤/VaR)
          └── LLM 软判断
      │
      ├── 📊 组合优化 Agent (新增) ← 个人定制
      │
      └── 💰 执行 Agent (下单/模拟)
          ├── Dry Run (模拟交易) ✓
          └── Alpaca API (实盘)
      │
      └── ✅ 测试框架 (Pytest + Mock LLM) ← 个人定制
          ├── Agent 单元测试 (6个Agent)
          ├── LLM 输出校验测试
          ├── 辩论机制场景测试
          └── 全链路集成测试

  技术栈: Python + LangGraph + LangChain + Pytest
  GitHub: github.com/bcefghj/multi-agent-trading-system
""")


def main():
    last_analysis = None
    while True:
        clear_screen()
        print_header()
        print_menu()

        choice = input("\n请输入选项 (1-7): ").strip()

        if choice == "1":
            run_single_analysis()
        elif choice == "2":
            run_portfolio_analysis()
        elif choice == "3":
            run_tests()
        elif choice == "4":
            show_last_result()
        elif choice == "5":
            run_backtest()
        elif choice == "6":
            show_architecture()
        elif choice == "7":
            print("\n👋 感谢使用 BK05086 量化交易系统！\n")
            break
        else:
            print("\n⚠️ 无效选项，请重新选择")

        if choice != "7":
            input("\n按 Enter 键继续...")


if __name__ == "__main__":
    main()
