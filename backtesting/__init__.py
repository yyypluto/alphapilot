"""
AlphaPilot Backtesting Framework
Options & Stock strategy backtesting with synthetic pricing.
"""

from backtesting.engine import BacktestEngine, Portfolio
from backtesting.metrics import compute_metrics
from backtesting.models import BacktestRequest, BacktestResult, StrategyConfig
from backtesting.options_pricing import BlackScholes
from backtesting.service import run_backtest

__all__ = [
    "BacktestEngine",
    "Portfolio",
    "BlackScholes",
    "compute_metrics",
    "StrategyConfig",
    "BacktestRequest",
    "BacktestResult",
    "run_backtest",
]
