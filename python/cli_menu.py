#!/usr/bin/env python3
"""
QuantAgent-Trading CLI 菜单 (Windows兼容版 - 无emoji)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def print_header():
    print("=" * 60)
    print("  QuantAgent-Trading 多Agent量化交易系统 v2.0")
    print("  6-Agent协作 + 组合优化 + AI测试框架 (92 tests)")
    print("=" * 60)


def print_menu():
    print()
    print("请选择操作:")
    print("  " + "-" * 40)
    print("  1. [分析] 分析单只股票")
    print("  2. [组合] 分析投资组合")
    print("  3. [测试] 运行测试套件")
    print("  4. [历史] 查看上次分析结果")
    print("  5. [回测] 运行回测")
    print("  6. [架构] 查看 Agent 架构")
    print("  7. [退出] 退出")
    print("  " + "-" * 40)


def run_single_analysis():
    """分析单只股票"""
    from graph.trading_graph import run_analysis

    ticker = input("\n请输入股票代码 (如 AAPL, MSFT, 600519.SS): ").strip().upper() or "AAPL"
    print(f"\n[..] 正在分析 {ticker}... (需要 LLM API Key)")

    try:
        result = run_analysis(ticker)

        print(f"\n{'=' * 50}")
        print(f"  [RESULT] {ticker} 分析结果")
        print(f"{'=' * 50}")

        for analysis in result.get("analyses", []):
            agent_name = {
                "fundamental": "基本面",
                "technical": "技术面",
                "sentiment": "情绪面",
            }.get(analysis["agent"], analysis["agent"])
            print(f"\n  [{agent_name}] 评分: {analysis['score']}/10")
            print(f"     信号: {analysis['signal']} | 理由: {analysis['reasoning']}")

        debate = result.get("debate_result", {})
        print(f"\n  [辩论] 结论: {debate.get('final_signal', 'N/A')}")
        print(f"     置信度: {debate.get('confidence', 0):.0%}")
        print(f"     建议: {debate.get('recommended_action', 'N/A')}")

        risk = result.get("risk_assessment", {})
        risk_status = "通过" if risk.get("approved") else "否决"
        print(f"\n  [风控] {risk_status}")
        if risk.get("hard_rule_violations"):
            print(f"     硬规则违规: {', '.join(risk['hard_rule_violations'])}")

        exec_res = result.get("execution_result", {})
        print(f"\n  [执行] 状态: {exec_res.get('status', 'N/A')}")
        print(f"     {exec_res.get('message', '')}")

        output_dir = Path(__file__).parent / "output"
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / f"analysis_{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n  [保存] 结果已保存至: {output_file}")

    except Exception as e:
        print(f"\n[ERR] 分析出错: {e}")
        print("   提示: 请确保已配置有效的 LLM API Key (.env 文件)")


def run_portfolio_analysis():
    """分析投资组合"""
    tickers = input("\n请输入股票代码，用逗号分隔 (如 AAPL,MSFT,GOOG): ").strip().upper()
    if not tickers:
        print("未输入任何股票代码")
        return

    ticker_list = [t.strip() for t in tickers.split(",") if t.strip()]
    print(f"\n[..] 正在分析组合: {', '.join(ticker_list)}")

    from graph.trading_graph import run_analysis

    results = {}
    for ticker in ticker_list:
        try:
            result = run_analysis(ticker)
            results[ticker] = result
            risk = result.get("risk_assessment", {})
            exec_res = result.get("execution_result", {})
            status = "OK" if risk.get("approved") else "否决"
            print(f"  {ticker}: {status} | {exec_res.get('status', 'N/A')}")
        except Exception as e:
            print(f"  {ticker}: ERR - {e}")

    print(f"\n[Done] 组合分析完成，分析了 {len(results)}/{len(ticker_list)} 只股票")


def run_tests():
    """运行测试套件"""
    print("\n[..] 运行测试套件...\n")

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
    )

    print(result.stdout[-1500:] if len(result.stdout) > 1500 else result.stdout)
    if result.stderr:
        print(result.stderr[-500:])


def show_last_result():
    """显示最近的分析结果"""
    output_dir = Path(__file__).parent / "output"
    if not output_dir.exists():
        print("\n[Info] 暂无分析结果")
        return

    files = sorted(output_dir.glob("analysis_*.json"), reverse=True)
    if not files:
        print("\n[Info] 暂无分析结果")
        return

    latest = files[0]
    print(f"\n[Info] 最新分析结果: {latest.name}")
    try:
        with open(latest, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str)[:1000])
    except Exception as e:
        print(f"[ERR] 读取失败: {e}")


def run_backtest():
    """运行回测"""
    ticker = input("\n请输入回测股票代码 (默认 AAPL): ").strip().upper() or "AAPL"
    print(f"\n[..] 正在回测 {ticker}...")

    try:
        from backtest.backtester import SimpleBacktester, print_backtest_report
        bt = SimpleBacktester(initial_capital=1_000_000)
        result = bt.run(ticker, "2025-01-01", "2025-08-31")
        print_backtest_report(result)
    except Exception as e:
        print(f"[ERR] 回测失败: {e}")
        print("   提示: 回测需要网络下载股票数据 (yfinance)")


def show_architecture():
    print()
    print("=" * 60)
    print("  QuantAgent-Trading - 系统架构")
    print("=" * 60)
    print()
    print("  输入: 股票代码 (如 AAPL)")
    print("      |")
    print("      +-- [并行] 基本面 | 技术面 | 情绪面")
    print("      |")
    print("      +-- [辩论] Bull -> Bear -> Judge (2轮)")
    print("      |")
    print("      +-- [风控] 硬规则 + LLM软判断 (一票否决)")
    print("      |")
    print("      +-- [组合] 行业分散度 + 相关性检查 (新增)")
    print("      |")
    print("      +-- [执行] 模拟下单 / 实盘")
    print()
    print("  技术栈: Python + LangGraph + LangChain + Pytest")
    print("  测试: 92个用例 | 覆盖率 87% | 7个Agent")
    print("  GitHub: github.com/sukaif/QuantAgent-Trading")
    print()


def main():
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
            print("\n  Bye! Thanks for using QuantAgent-Trading.\n")
            break
        else:
            print("\n  无效选项，请重新选择")

        if choice != "7":
            input("\n按 Enter 键继续...")


if __name__ == "__main__":
    main()
