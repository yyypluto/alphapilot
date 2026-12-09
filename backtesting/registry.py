"""
Central strategy registry shared by the CLI, Streamlit app, and backtest services.
"""

from __future__ import annotations

from typing import Any, Dict

from backtesting.models import StrategyConfig


_STRATEGY_CONFIGS = {
    "buy_and_hold_custom": StrategyConfig(
        key="buy_and_hold_custom",
        name="Buy & Hold",
        display_name="📦 Buy & Hold 自定义标的",
        description="输入任意 A 股或美股 ticker，满仓买入并持有，用于验证数据链和网页回测结果",
        ticker="600000.SH",
        tickers_needed=("600000.SH",),
        iv_scale=1.0,
        allow_custom_ticker=True,
    ),
    "dividend_lowvol_ma250_rsi": StrategyConfig(
        key="dividend_lowvol_ma250_rsi",
        name="Dividend Low Vol MA250 + RSI",
        display_name="📈 红利低波 MA250 + RSI 择时",
        description="以 MA250 过滤大趋势，在上升趋势内用 RSI 做低吸和高位止盈，默认回测 512890.SH",
        ticker="512890.SH",
        tickers_needed=("512890.SH",),
        iv_scale=1.0,
        allow_custom_ticker=True,
    ),
    "dividend_lowvol_ma250_rsi_tiered": StrategyConfig(
        key="dividend_lowvol_ma250_rsi_tiered",
        name="Dividend Low Vol MA250 + RSI Tiered",
        display_name="📊 红利低波 MA250 + RSI 分层仓位",
        description="用 MA250 区分趋势环境，再按 RSI 的低/中/高区间动态调整仓位，默认回测 512890.SH",
        ticker="512890.SH",
        tickers_needed=("512890.SH",),
        iv_scale=1.0,
        allow_custom_ticker=True,
    ),
    "dividend_lowvol_ma250_takeprofit": StrategyConfig(
        key="dividend_lowvol_ma250_takeprofit",
        name="Dividend Low Vol MA250 + 10% TP",
        display_name="💹 红利低波 MA250 + 10% 止盈",
        description="MA250 只作为买入过滤，不因跌破年线卖出；卖出只看本轮涨幅达到 10% 或 RSI 超买",
        ticker="512890.SH",
        tickers_needed=("512890.SH",),
        iv_scale=1.0,
        allow_custom_ticker=True,
    ),
    "dividend_lowvol_rsi_only": StrategyConfig(
        key="dividend_lowvol_rsi_only",
        name="Dividend Low Vol RSI Only (47/63)",
        display_name="🎯 红利低波 纯RSI择时 (47/63)",
        description="纯 RSI 机械择时：RSI ≤ 47 买入、RSI ≥ 63 卖出，不依赖 MA 趋势过滤",
        ticker="512890.SH",
        tickers_needed=("512890.SH",),
        iv_scale=1.0,
        allow_custom_ticker=True,
    ),
    "pmcc": StrategyConfig(
        key="pmcc",
        name="PMCC (LEAPS Diagonal)",
        display_name="📞 PMCC 对角价差",
        description="买入LEAPS长期Call + 持续卖出短期OTM Call赚取权利金",
        ticker="QQQ",
        tickers_needed=("QQQ",),
        iv_scale=1.15,
    ),
    "leaps_call": StrategyConfig(
        key="leaps_call",
        name="LEAPS Call Only",
        display_name="🧱 LEAPS 单腿多头",
        description="只持有并滚动深度实值 LEAPS Call，不卖短 Call，用来隔离长 Call 本身的收益/回撤特征",
        ticker="QQQ",
        tickers_needed=("QQQ",),
        iv_scale=1.15,
    ),
    "put_credit_spread": StrategyConfig(
        key="put_credit_spread",
        name="Put Credit Spread",
        display_name="🛡️ Put Credit Spread",
        description="卖出OTM Put信用价差，高胜率策略，定义最大风险",
        ticker="QQQ",
        tickers_needed=("QQQ",),
        iv_scale=1.15,
    ),
    "wheel": StrategyConfig(
        key="wheel",
        name="Wheel (SCHG)",
        display_name="🎡 Wheel 轮转",
        description="卖Put被行权后卖Covered Call，循环赚取权利金",
        ticker="SCHG",
        tickers_needed=("SCHG",),
        iv_scale=1.20,
    ),
    "hydra_pmcc": StrategyConfig(
        key="hydra_pmcc",
        name="Hydra(Simple) + PMCC",
        display_name="🐉 Hydra + PMCC (简易)",
        description="Hydra状态机 + PMCC期权策略组合",
        ticker="QQQ",
        tickers_needed=("QQQ", "GLD"),
        iv_scale=1.15,
    ),
    "hydra_pmcc_soxx": StrategyConfig(
        key="hydra_pmcc_soxx",
        name="Hydra(SOXX) + PMCC",
        display_name="🐉 Hydra(SOXX) + PMCC",
        description="Hydra V6完整版(SOXX背离) + PMCC期权策略",
        ticker="QQQ",
        tickers_needed=("QQQ", "GLD", "SOXX"),
        iv_scale=1.15,
    ),
    "hydra_v6": StrategyConfig(
        key="hydra_v6",
        name="Hydra V6 ETF Rotation",
        display_name="🚀 Hydra V6 ETF轮动",
        description="三态状态机: QLD(进攻) → QQQ(防御) → GLD+Cash(避险+阶梯抄底)",
        ticker="QQQ",
        tickers_needed=("QQQ", "QLD", "GLD", "SOXX"),
        iv_scale=1.0,
    ),
    "hydra_v7": StrategyConfig(
        key="hydra_v7",
        name="Hydra V7 Canary Defense",
        display_name="🧭 Hydra V7 Canary Defense",
        description="只替换防御层: 用 QQQ/SOXX 的 5% Canary 快跌信号决定 QLD → QQQ，Escape 规则保持 V6 原样",
        ticker="QQQ",
        tickers_needed=("QQQ", "QLD", "GLD", "SOXX"),
        iv_scale=1.0,
    ),
    "hydra_v8": StrategyConfig(
        key="hydra_v8",
        name="Hydra V8 Canary + PMCC",
        display_name="🛰️ Hydra V8 Canary + PMCC",
        description="保留 Canary Defense + Escape 框架，但把进攻腿从 QLD 换成 PMCC，用来检验收益究竟来自状态机还是期权结构",
        ticker="QQQ",
        tickers_needed=("QQQ", "GLD", "SOXX"),
        iv_scale=1.15,
    ),
}


def get_strategy_config(key: str) -> StrategyConfig:
    try:
        return _STRATEGY_CONFIGS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown strategy: {key}") from exc


def list_strategy_configs() -> list[StrategyConfig]:
    return list(_STRATEGY_CONFIGS.values())


def build_runner_registry() -> Dict[str, Dict[str, Any]]:
    return {key: cfg.runner_config() for key, cfg in _STRATEGY_CONFIGS.items()}


def build_app_registry() -> Dict[str, Dict[str, Any]]:
    return {key: cfg.app_config() for key, cfg in _STRATEGY_CONFIGS.items()}


STRATEGIES = build_runner_registry()


def resolve_strategy_ticker(name: str, ticker_override: str | None = None) -> str:
    config = get_strategy_config(name)
    if config.allow_custom_ticker:
        candidate = (ticker_override or config.ticker).strip().upper()
        return candidate or config.ticker
    return config.ticker


def resolve_strategy_tickers(name: str, ticker_override: str | None = None) -> tuple[str, ...]:
    config = get_strategy_config(name)
    if config.allow_custom_ticker:
        return (resolve_strategy_ticker(name, ticker_override),)
    return config.tickers_needed


def create_strategy(name: str, ticker_override: str | None = None):
    """Factory to create strategy instances."""
    if name == "buy_and_hold_custom":
        from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy

        return BuyAndHoldStrategy(ticker=resolve_strategy_ticker(name, ticker_override))
    if name == "dividend_lowvol_ma250_rsi":
        from backtesting.strategies.dividend_lowvol_ma250_rsi import (
            DividendLowVolMA250RSIStrategy,
        )

        return DividendLowVolMA250RSIStrategy(
            ticker=resolve_strategy_ticker(name, ticker_override)
        )
    if name == "dividend_lowvol_ma250_rsi_tiered":
        from backtesting.strategies.dividend_lowvol_ma250_rsi import (
            DividendLowVolMA250RSITieredStrategy,
        )

        return DividendLowVolMA250RSITieredStrategy(
            ticker=resolve_strategy_ticker(name, ticker_override)
        )
    if name == "dividend_lowvol_ma250_takeprofit":
        from backtesting.strategies.dividend_lowvol_ma250_rsi import (
            DividendLowVolMA250TakeProfitStrategy,
        )

        return DividendLowVolMA250TakeProfitStrategy(
            ticker=resolve_strategy_ticker(name, ticker_override)
        )
    if name == "dividend_lowvol_rsi_only":
        from backtesting.strategies.dividend_lowvol_ma250_rsi import (
            DividendLowVolRSIOnlyStrategy,
        )

        return DividendLowVolRSIOnlyStrategy(
            ticker=resolve_strategy_ticker(name, ticker_override)
        )
    if name == "pmcc":
        from backtesting.strategies.pmcc import PMCCStrategy

        return PMCCStrategy(ticker="QQQ")
    if name == "leaps_call":
        from backtesting.strategies.leaps_call import LEAPSCallStrategy

        return LEAPSCallStrategy(ticker="QQQ")
    if name == "put_credit_spread":
        from backtesting.strategies.put_credit_spread import PutCreditSpreadStrategy

        return PutCreditSpreadStrategy(ticker="QQQ")
    if name == "wheel":
        from backtesting.strategies.wheel import WheelStrategy

        return WheelStrategy(ticker="SCHG")
    if name == "hydra_pmcc":
        from backtesting.strategies.hydra_pmcc import HydraPMCCStrategy

        return HydraPMCCStrategy(ticker="QQQ", state_mode="simple")
    if name == "hydra_pmcc_soxx":
        from backtesting.strategies.hydra_pmcc import HydraPMCCStrategy

        return HydraPMCCStrategy(ticker="QQQ", state_mode="soxx")
    if name == "hydra_v6":
        from backtesting.strategies.hydra_v6 import HydraV6Strategy

        return HydraV6Strategy(ticker="QQQ")
    if name == "hydra_v7":
        from backtesting.strategies.hydra_v6 import HydraV6Strategy

        return HydraV6Strategy(
            ticker="QQQ",
            strategy_name="Hydra V7 Canary Defense",
            defense_mode="canary",
        )
    if name == "hydra_v8":
        from backtesting.strategies.hydra_v8 import HydraV8Strategy

        return HydraV8Strategy(ticker="QQQ")

    raise ValueError(f"Unknown strategy: {name}")


def create_benchmark(ticker: str):
    from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy

    return BuyAndHoldStrategy(ticker=ticker)
