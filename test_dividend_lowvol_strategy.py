import numpy as np
import pandas as pd

from backtesting.engine import BacktestEngine
from backtesting.models import BacktestRequest
from backtesting.service import run_backtest
from backtesting.strategies.dividend_lowvol_ma250_rsi import (
    DividendLowVolMA250RSIStrategy,
    DividendLowVolMA250TakeProfitStrategy,
    DividendLowVolMA250RSITieredStrategy,
    DividendLowVolRSIOnlyStrategy,
)


def test_dividend_lowvol_strategy_reenters_pullbacks_and_exits_on_trend_break():
    dates = pd.date_range("2024-01-01", periods=135, freq="B")
    prices = np.concatenate(
        [
            np.linspace(100.0, 150.0, 70),
            np.linspace(150.0, 178.0, 10),
            np.linspace(178.0, 156.0, 15),
            np.linspace(156.0, 185.0, 10),
            np.linspace(185.0, 118.0, 30),
        ]
    )
    data = pd.DataFrame(
        {
            "512890.SH": prices,
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    engine = BacktestEngine(
        data=data,
        strategy=DividendLowVolMA250RSIStrategy(
            ticker="512890.SH",
            ma_period=60,
            rsi_period=14,
            buy_rsi=45.0,
            sell_rsi=65.0,
        ),
        initial_cash=100_000.0,
        iv_scale=1.0,
    )
    portfolio = engine.run()

    buy_trades = [trade for trade in portfolio.trades if trade.action == "BUY_STOCK"]
    sell_trades = [trade for trade in portfolio.trades if trade.action == "SELL_STOCK"]

    assert len(buy_trades) >= 2
    assert len(sell_trades) >= 2
    assert "512890.SH" not in portfolio.stock_positions


def test_run_backtest_with_dividend_lowvol_strategy_and_custom_cn_ticker():
    dates = pd.date_range("2024-01-01", periods=90, freq="B")
    data = pd.DataFrame(
        {
            "512890.SH": np.linspace(1.0, 1.3, len(dates)),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="dividend_lowvol_ma250_rsi",
            ticker_override="512890.SH",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.strategy_key == "dividend_lowvol_ma250_rsi"
    assert result.benchmark_ticker == "512890.SH"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty


def test_dividend_lowvol_tiered_target_weight_schedule():
    strategy = DividendLowVolMA250RSITieredStrategy(
        ticker="512890.SH",
        low_rsi_threshold=40.0,
        high_rsi_threshold=70.0,
        uptrend_weights=(0.7, 0.6, 0.3),
        downtrend_weights=(0.7, 0.6, 0.0),
    )

    assert strategy._target_weight(True, 35.0) == 0.7
    assert strategy._target_weight(True, 55.0) == 0.6
    assert strategy._target_weight(True, 75.0) == 0.3
    assert strategy._target_weight(False, 55.0) == 0.6
    assert strategy._target_weight(False, 75.0) == 0.0


def test_run_backtest_with_dividend_lowvol_tiered_strategy_and_custom_cn_ticker():
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    data = pd.DataFrame(
        {
            "512890.SH": np.concatenate(
                [
                    np.linspace(1.0, 1.2, 40),
                    np.linspace(1.2, 1.1, 20),
                    np.linspace(1.1, 1.35, 60),
                ]
            ),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="dividend_lowvol_ma250_rsi_tiered",
            ticker_override="512890.SH",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.strategy_key == "dividend_lowvol_ma250_rsi_tiered"
    assert result.benchmark_ticker == "512890.SH"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty


def test_dividend_lowvol_takeprofit_does_not_exit_only_on_ma_break():
    dates = pd.date_range("2024-01-01", periods=70, freq="B")
    prices = np.concatenate(
        [
            np.linspace(100.0, 90.0, 20),
            np.linspace(90.0, 100.0, 20),
            np.linspace(100.0, 95.0, 30),
        ]
    )
    data = pd.DataFrame(
        {
            "512890.SH": prices,
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    engine = BacktestEngine(
        data=data,
        strategy=DividendLowVolMA250TakeProfitStrategy(
            ticker="512890.SH",
            ma_period=10,
            rsi_period=14,
            buy_rsi=35.0,
            overbought_rsi=90.0,
            profit_target=0.30,
        ),
        initial_cash=100_000.0,
        iv_scale=1.0,
    )
    portfolio = engine.run()

    assert "512890.SH" in portfolio.stock_positions
    sell_trades = [trade for trade in portfolio.trades if trade.action == "SELL_STOCK"]
    assert not sell_trades


def test_run_backtest_with_dividend_lowvol_takeprofit_strategy_and_custom_cn_ticker():
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    data = pd.DataFrame(
        {
            "512890.SH": np.concatenate(
                [
                    np.linspace(1.0, 1.2, 40),
                    np.linspace(1.2, 1.32, 20),
                    np.linspace(1.32, 1.18, 60),
                ]
            ),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="dividend_lowvol_ma250_takeprofit",
            ticker_override="512890.SH",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.strategy_key == "dividend_lowvol_ma250_takeprofit"
    assert result.benchmark_ticker == "512890.SH"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty


# ── Tests for DividendLowVolRSIOnlyStrategy ──


def test_rsi_only_buys_at_47_sells_at_63():
    """The strategy should buy when RSI dips ≤47, sell when RSI rises ≥63."""
    dates = pd.date_range("2024-01-01", periods=135, freq="B")
    # Create a price pattern: gradual decline → recovery → surge
    prices = np.concatenate(
        [
            np.linspace(100.0, 80.0, 50),   # decline drives RSI low
            np.linspace(80.0, 85.0, 20),     # mild recovery, RSI stays moderate
            np.linspace(85.0, 130.0, 35),    # surge drives RSI high
            np.linspace(130.0, 100.0, 30),   # pullback
        ]
    )
    data = pd.DataFrame(
        {
            "512890.SH": prices,
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    engine = BacktestEngine(
        data=data,
        strategy=DividendLowVolRSIOnlyStrategy(
            ticker="512890.SH",
            buy_rsi=47.0,
            sell_rsi=63.0,
        ),
        initial_cash=100_000.0,
        iv_scale=1.0,
    )
    portfolio = engine.run()

    buy_trades = [t for t in portfolio.trades if t.action == "BUY_STOCK"]
    sell_trades = [t for t in portfolio.trades if t.action == "SELL_STOCK"]

    assert len(buy_trades) >= 1, "Should have at least 1 buy when RSI dips"
    assert len(sell_trades) >= 1, "Should have at least 1 sell when RSI surges"


def test_run_backtest_with_rsi_only_strategy():
    """End-to-end: run_backtest with the rsi_only key works correctly."""
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    data = pd.DataFrame(
        {
            "512890.SH": np.concatenate(
                [
                    np.linspace(1.0, 0.8, 40),
                    np.linspace(0.8, 1.3, 40),
                    np.linspace(1.3, 1.1, 40),
                ]
            ),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="dividend_lowvol_rsi_only",
            ticker_override="512890.SH",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.strategy_key == "dividend_lowvol_rsi_only"
    assert result.benchmark_ticker == "512890.SH"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty


def test_rsi_only_stays_flat_between_thresholds():
    """No trades when RSI stays between 47 and 63 throughout."""
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    # Gentle uptrend keeps RSI in the 48-62 range (between thresholds)
    prices = np.linspace(100.0, 110.0, len(dates))
    data = pd.DataFrame(
        {
            "512890.SH": prices,
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    engine = BacktestEngine(
        data=data,
        strategy=DividendLowVolRSIOnlyStrategy(
            ticker="512890.SH",
            buy_rsi=47.0,
            sell_rsi=63.0,
        ),
        initial_cash=100_000.0,
        iv_scale=1.0,
    )
    portfolio = engine.run()

    # No trades should have been triggered
    assert len(portfolio.trades) == 0, f"Expected 0 trades, got {len(portfolio.trades)}"
