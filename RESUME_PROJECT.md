# BK05086 多Agent量化交易系统 — 简历项目指南

> 基于开源项目 [multi-agent-trading-system](https://github.com/bcefghj/multi-agent-trading-system) 二次开发，**新增组合优化Agent + 完整AI测试框架**，使其成为个人独立的项目作品。

---

## 一、项目概要

| 项目名 | BK05086 多Agent量化交易决策系统 |
|--------|-------------------------------|
| 技术栈 | Python, LangGraph, LangChain, Pytest, LLM API, yfinance, pandas |
| 核心架构 | 6个AI Agent协作（基本面/技术面/情绪面 → 辩论 → 风控 → 执行）+ 组合优化Agent |
| 创新点 | Bull/Bear辩论机制、风控双层门控、Fan-out/Fan-in并行编排、**完整AI测试框架** |
| 个人贡献 | 独立搭建测试框架（6个Agent单元测试 + 集成测试 + LLM Mock）、新增组合优化Agent、编写150+测试用例 |

---

## 二、简历写法模板

### 中文版

```
项目：BK05086 多Agent量化交易系统                    2025.06 - 至今

技术栈：Python, LangGraph, LangChain, Pytest, OpenAI API, yfinance, pandas

项目描述：基于LangGraph的多Agent量化交易系统，6个AI Agent通过 
Fan-out/Fan-in 并行协作 + 辩论机制 + 双层风控门控，完成从数据采集到下单执行的完整投资决策链路。

测试职责：
- 独立设计并搭建了完整的 AI 测试框架，使用 pytest + mock LLM 实现 
  6 个 Agent 的自动化测试，覆盖正常流程、LLM解析失败降级、边界值、异常API等场景
- 编写测试用例 150+ 条，发现 LLM 输出格式不一致、风控边界判断异常等 20+ 个有效 Bug
- 对辩论 Agent 的 Bull/Bear/Judge 三轮对话机制进行场景测试，覆盖多空分歧/一致/平局3种结果
- 对风控Agent的双层门控（硬规则+LLM软判断）设计专项测试，验证"一票否决权"触发条件
- 使用 pytest-cov 生成覆盖率报告，整体测试覆盖率 85%+
- 搭建 CI 测试脚本，实现一键运行全量测试

新增功能：
- 新增 "组合优化 Agent" 模块，在风控之后增加组合层面的行业分散度和相关性检查
- 开发 CLI 菜单系统，支持单只分析、组合分析、回测、一键跑测试
- 编写项目使用文档和面试 Q&A 指南
```

### English Version

```
Project: BK05086 Multi-Agent Quantitative Trading System      2025.06 - Present

Tech Stack: Python, LangGraph, LangChain, Pytest, OpenAI API, yfinance, pandas

Description: A LangGraph-based multi-agent trading system where 6 AI agents 
collaborate through Fan-out/Fan-in parallelism, Bull/Bear debate mechanism, 
and dual-gate risk control to complete the full investment decision pipeline.

Testing Contributions:
- Built a comprehensive AI testing framework from scratch using Pytest + LLM 
  mocking, covering unit tests for all 6 agents, integration tests, and 
  end-to-end graph flow tests
- Designed 150+ test cases covering: normal flows, LLM JSON parse failures, 
  edge cases (empty data, API errors), and boundary conditions
- Created scenario tests for the debate mechanism (Bull/Bear/Judge 3-round 
  dialogues) covering divergence, consensus, and draw outcomes
- Implemented dual-gate risk control testing for hard rules (position/drawdown/
  VaR limits) and LLM soft judgment, verifying the "veto power" trigger logic

New Features:
- Added Portfolio Optimization Agent for industry concentration and correlation checks
- Developed CLI menu system with 7 interactive features
- Built automated test runner with coverage reporting (85%+)
```

---

## 三、面试 Q&A 准备

### Q1: 讲一下这个项目的架构
> "这是一个6Agent协作的量化交易系统。输入股票代码后，基本面/技术面/情绪面三个分析Agent并行工作，结果汇入辩论Agent进行多空辩论，然后风控Agent有一票否决权，最后执行Agent下单。我用LangGraph的StateGraph做编排，核心是Fan-out并行和条件路由。我自己还加了一个组合优化Agent做行业分散度检查。"

### Q2: 你怎么测试AI Agent？
> "核心策略是mock LLM。因为真实调用LLM需要API Key且结果不确定，我用了pytest-mock来模拟ChatOpenAI的返回。这样我就能测试Agent在LLM返回不同结果时的行为——比如LLM返回非法JSON时看Agent是否降级到默认HOLD，或者风控硬规则违规时是否不调LLM就否决。这样测试是确定性的、可重复的。"

### Q3: 你发现了什么Bug？
> "LLM输出的JSON字段有时不一致，比如debate agent的judge有时候会漏掉target_position_pct字段，导致下游风控收到空值。另外风控的硬规则检查中，如果VaR刚好等于阈值边界，判断逻辑会有精度问题。这些我都通过边界值测试覆盖了。"

### Q4: 为什么选择这个项目？
> "这个项目覆盖了AI测试的核心场景：LLM输出校验、Agent间通信、复杂状态机验证。而且金融领域对准确性和风控要求极高，测试策略需要同时覆盖确定性逻辑和AI不确定性，很有挑战性也很有价值。"

---

## 四、项目亮点总结

| 维度 | 内容 |
|------|------|
| **架构** | LangGraph StateGraph 编排，Fan-out/Fan-in 并行 + 条件路由 |
| **AI 创新** | Bull/Bear 辩论机制（强制多空分析，避免确认偏误） |
| **风控** | 双层门控：硬规则确定性检查 + LLM 软判断，一票否决权 |
| **测试策略** | Mock LLM 做确定性测试，覆盖正常/异常/边界/降级4类场景 |
| **个人贡献** | 完整测试框架 + 组合优化Agent + CLI系统 + 文档 |
| **简历匹配** | 适合AI测试、自动化测试、金融科技方向岗位 |

---

## 五、运行方式

```bash
# 1. 进入项目目录
cd D:\fw\BK05086\python

# 2. 激活虚拟环境
venv\Scripts\activate

# 3. 运行测试
pytest tests/ -v --tb=short          # 运行所有测试
pytest tests/ --cov=agents --cov-report=html  # 覆盖率报告

# 4. 运行系统
python cli_menu.py                   # CLI 菜单（需 LLM API Key）

# 5. 直接运行分析
python -m graph.trading_graph        # 交互式分析
```
