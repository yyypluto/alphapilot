"""
Shared data models for the backtesting package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd


@dataclass(frozen=True)
class StrategyConfig:
    """Static metadata for a backtestable strategy."""

    key: str
    name: str
    display_name: str
    description: str
    ticker: str
    tickers_needed: tuple[str, ...]
    iv_scale: float = 1.0
    allow_custom_ticker: bool = False

    def runner_config(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ticker": self.ticker,
            "tickers_needed": list(self.tickers_needed),
            "iv_scale": self.iv_scale,
            "allow_custom_ticker": self.allow_custom_ticker,
        }

    def app_config(self) -> Dict[str, Any]:
        return {
            "name": self.display_name,
            "desc": self.description,
            "tickers": list(self.tickers_needed),
            "default_ticker": self.ticker,
            "allow_custom_ticker": self.allow_custom_ticker,
        }


@dataclass(frozen=True)
class BacktestRequest:
    """Normalized input for a backtest run."""

    strategy_key: str
    years: int = 5
    initial_cash: float = 100_000.0
    backend: str = "legacy"
    data_provider: str = "auto"
    ticker_override: Optional[str] = None
    force_refresh: bool = False
    cache_name: Optional[str] = None
    data: Optional[pd.DataFrame] = None
    execution_timing: str = "next_open"  # "next_open" | "next_close" | "same_close"
    slippage_bps: float = 5.0
    commission_bps: float = 0.0
    min_commission: float = 0.0
    commission_per_contract: float = 0.0
    cash_interest_mode: str = "rfr"  # "rfr" | "fixed" | "none"
    cash_interest_rate: float = 0.0
    cash_interest_spread_bps: float = 0.0
    delta_rebalance: bool = True
    include_ohlc: Optional[bool] = None


@dataclass
class BacktestResult:
    """Normalized output for a backtest run."""

    backend: str
    strategy: StrategyConfig
    data: pd.DataFrame
    equity: pd.Series
    metrics: Dict[str, Any]
    benchmark_equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    benchmark_name: Optional[str] = None
    benchmark_ticker: Optional[str] = None
    trades: list[Any] = field(default_factory=list)
    raw_portfolio: Any = None

    @property
    def strategy_key(self) -> str:
        return self.strategy.key

    @property
    def strategy_name(self) -> str:
        return self.strategy.name

    @property
    def data_start(self) -> Optional[pd.Timestamp]:
        if self.data.empty:
            return None
        return self.data.index.min()

    @property
    def data_end(self) -> Optional[pd.Timestamp]:
        if self.data.empty:
            return None
        return self.data.index.max()

    @property
    def trading_days(self) -> int:
        return len(self.data)
