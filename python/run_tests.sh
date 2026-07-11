#!/bin/bash
# BK05086 多Agent量化交易系统 - 测试运行脚本
# 用法: bash run_tests.sh [选项]
# 选项:
#   all       运行所有测试 (默认)
#   unit      仅运行单元测试 (排除集成测试)
#   coverage  运行测试并生成覆盖率报告
#   report    打开覆盖率报告 (HTML)

VENV_DIR="$(dirname "$0")/venv"
if [ -d "$VENV_DIR/Scripts" ]; then
    PYTHON="$VENV_DIR/Scripts/python"
elif [ -d "$VENV_DIR/bin" ]; then
    PYTHON="$VENV_DIR/bin/python"
else
    PYTHON="python"
fi

TEST_DIR="$(dirname "$0")/tests"
MODE="${1:-all}"

echo "========================================"
echo " BK05086 多Agent量化交易系统 - 测试套件"
echo "========================================"
echo "Python: $($PYTHON --version)"
echo "模式: $MODE"
echo "========================================"
echo ""

case "$MODE" in
    all)
        echo "▶️  运行所有测试..."
        $PYTHON -m pytest "$TEST_DIR" -v --tb=short
        ;;
    unit)
        echo "▶️  运行单元测试..."
        $PYTHON -m pytest "$TEST_DIR" -v --tb=short \
            -k "not integration and not e2e"
        ;;
    coverage)
        echo "▶️  运行测试并生成覆盖率报告..."
        $PYTHON -m pytest "$TEST_DIR" -v --tb=short \
            --cov="$(dirname "$0")/agents" \
            --cov="$(dirname "$0")/graph" \
            --cov="$(dirname "$0")/backtest" \
            --cov-report=term \
            --cov-report=html:"$(dirname "$0")/coverage_report"
        echo ""
        echo "📊 覆盖率报告已生成: coverage_report/index.html"
        ;;
    report)
        REPORT="$(dirname "$0")/coverage_report/index.html"
        if [ -f "$REPORT" ]; then
            echo "▶️  打开覆盖率报告..."
            start "$REPORT" 2>/dev/null || open "$REPORT" 2>/dev/null || \
                echo "报告位置: $REPORT"
        else
            echo "❌ 覆盖率报告不存在，请先运行: bash run_tests.sh coverage"
        fi
        ;;
    *)
        echo "❌ 未知模式: $MODE"
        echo "用法: bash run_tests.sh [all|unit|coverage|report]"
        exit 1
        ;;
esac

echo ""
echo "========================================"
echo " ✅ 测试完成"
echo "========================================"
