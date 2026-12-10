# 个人量化与投研项目

盘点日期 2026-12-10。状态根据本地代码、项目文档、历史会话及知识库记录整理。腾讯云运行情况沿用最近一次盘点记录。

架构边界、数据契约和阶段门禁见 [`QUANT_ARCHITECTURE.md`](./QUANT_ARCHITECTURE.md)。下表按「研发三支柱」和「独立应用层」分组。

## 研发主线（单数据源 + 两段接力）

`quant_agent_lab`（Tushare 校验仓 + 因子挖掘）→ 目标权重 JSON → `lianghua`（开盘整手 + 止损终审回放）。`cnequity-lake` 降级为备用历史湖。

| 项目 | 角色 | 目标 | 仓库与入口 | 数据源 | 当前状态 | 下一步 |
| --- | --- | --- | --- | --- | --- | --- |
| A 股研究仓与因子挖掘 | 唯一主力数据源 + 因子挖掘 | 维护不可变 Tushare 快照与 PIT 财务/申万行业扩展层，开展预登记因子研究并产出目标权重 JSON | `~/Projects/test_python/quant_agent_lab`，`bin/qalab`、`tools/ashare_extend_fundamentals.py`、`tools/ashare_classic_strategy_validation.py` | 正式快照 `c5e38c...407f`（34/34 质检通过）+ `research_catalog.duckdb`（`fina_indicator` 99.9% + 申万 2021 历史行业 98.8%） | 已修复退市强平，完成 45 组经典策略可靠性验收（2015–2024，零前视、账务误差 `3.1e-15`）；relay 已直接调用其选股函数生成信号契约记录。封存期数据体检已完成，`fina_indicator` PIT 端到端零泄漏 | 持久化订单与拦截明细（当前只落 `summary.json`，relay 无法做交易级对账）；修复 `2022-10-31` 北交所 `daily_basic` 整行复制与 39 处申万行业空洞，详见 [`QUANT_ARCHITECTURE.md`](./QUANT_ARCHITECTURE.md) 第七节 |
| A 股精细执行回放 | 终审回测框架 | 直读 `research_catalog.duckdb` 与目标权重 JSON，检验次日开盘成交、100 股整手、5 元最低佣金、滑点、止损与资金规模容量 | `~/Projects/lianghua`，`qalab_replay.py`、`engine_v3.py` | 直读 `quant_agent_lab` 的 `research_catalog.duckdb`（不再依赖 1.5GB 重复 JSON 导出） | `qalab_replay.py` 两段接力终审回放已落地，131 项单测通过（引擎语句覆盖率 99.5%，含数据加载层与编排层；4 行未覆盖为 SQL 已过滤的 Python 侧封存兜底、不可达的 loader spec 兜底与 `__main__` 入口）；50 万 / 200 万 × 5/10bps × 有无止损矩阵与 parity 对账跑已出报告。已修复失效涨跌停区间误拦截与停牌 bar 按前收估值；每组回放披露未建模红利税敞口 | 定位 2015 / 2018 年与研究层的残差（依赖研究层补齐订单明细）；评估 200 万以上资金容量与止损参数；红利税仍需数据源侧补 `dividend` 表才能真正计提，详见 [`QUANT_ARCHITECTURE.md`](./QUANT_ARCHITECTURE.md) 第七节 |
| A 股历史数据湖（备用） | 备用归档 | 保留 2005–2026 日线备份，供历史实验对照 | `~/Projects/cnequity-lake`，`cne check --config configs/cnequity.toml` | CNEquity / Baostock | 估值仅覆盖 ~42%、缺沪市历史 ST，降级为备用，不阻塞主线 | 仅在需要 2005–2009 超长历史日线时按需补齐 |

## 独立应用层

应用仓库只消费已发布的快照和账本，不写入数据湖，不修改预登记记录。

| 项目 | 目标 | 仓库与入口 | 数据源 | 当前状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| AlphaPilot 与持仓账本 | 核对交易、现金、仓位和收益，在同一界面复盘 | `~/Projects/investing` 的 `uv run streamlit run app.py`，账本入口 `uv run python -m portfolio_ledger` | Schwab 成交邮件与经审核的导入记录，主库 `data/portfolio_ledger.db`，行情按市场取本地缓存及已配置数据源 | 已有持仓、流水、待审队列和快照导出 | 对账校验成交、现金与费用。投研工作台读取账本快照，避免重复维护持仓 |
| 美股 ETF、期权与执行回测 | 验证 Hydra、Canary、均线缓冲和回撤防御，核算期权执行成本 | `investing/backtesting/service.py`、`research/hydra_step2_walkforward.py`、`lean/algorithms/hydra_v6.py` | 缓存的 QQQ、QLD、SOXX 等 ETF 日线及期权数据 | Python 回测和 LEAN 冒烟链路已有，实盘数据桥接仍待完成。期权策略受账户权限约束 | 同时比较 QQQ 与 QLD 的持有基线，统一 T+1 执行、费率和样本外窗口，再验证 LEAN 与 Python 的成交及净值一致性 |
| 多市场投研工作台 | 集中处理问股、财务和公告分析、报告归档与市场复盘 | `~/Projects/data_analysis_stock/daily_stock_analysis_tnt_integration`，`python main.py --webui` | AkShare、Baostock、YFinance 等行情源，按配置使用 TickFlow/Tushare 等；公告和检索结果 | TnT 集成后已有 Web 与 API 入口，本地代码已做检查点 | 对当前 AkShare 版本复测失败端点。用固定标的验收行情、公告、持仓快照和报告归档 |
| 红利 ETF 研究与盘后监控 | 在同一口径下验证红利择时规则，工作日推送盘后观察 | `investing/research/dividend_etf_strategy_matrix.py`、`investing/scripts/dividend_daily_brief.py`，腾讯云 `~/dividend_monitor/dividend_daily_brief.py` | Tushare 交易日历和 ETF 日线；历史比较使用各品种有覆盖的指数或 ETF 序列 | 知识库记录腾讯云经 Hermes 推送微信简报，代码包含 MA120 乖离率与 RSI14 双信号 | 对齐本地和云端的配置及交易日输出。以同一标的、样本和费率比较 RSI 与均线规则，核验旧通知链路是否仍运行 |
