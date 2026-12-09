import datetime as dt
import numpy as np
import pandas as pd
import pytest

from backtesting.engine import BacktestEngine
from backtesting.metrics import compute_metrics, sortino_ratio
from backtesting.models import BacktestRequest
from backtesting.service import run_backtest
from backtesting.strategies.base import Strategy


class _ScheduledWeightStrategy(Strategy):
    """Test helper that submits predetermined target weights on chosen bar indices."""

    def __init__(self, schedule):
        super().__init__(ticker="QQQ", name="Scheduled")
        self.schedule = schedule

    def on_bar(self, date, bar_data, portfolio, engine):
        idx = bar_data["row_index"]
        if idx in self.schedule:
            engine.submit_target_weights(self.schedule[idx], reason=f"step_{idx}")


def test_next_open_execution_uses_next_day_open_and_absorbs_overnight_gap():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    data = pd.DataFrame(
        {
            "QQQ": [100.0, 120.0, 110.0, 100.0],
            "QQQ__open": [100.0, 110.0, 100.0, 95.0],
            "VIX": [18.0, 18.0, 18.0, 18.0],
            "RFR": [0.0, 0.0, 0.0, 0.0],
        },
        index=dates,
    )
    # Signal buy at day 0 close (100), signal exit at day 1 close (120)
    strat = _ScheduledWeightStrategy({0: {"QQQ": 1.0}, 1: {"CASH": 1.0}})
    engine = BacktestEngine(
        data=data,
        strategy=strat,
        initial_cash=11_000.0,
        execution_timing="next_open",
        slippage_bps=0.0,
        commission_bps=0.0,
        cash_interest_mode="none",
    )
    portfolio = engine.run()

    assert engine.execution_metadata()["execution_price_source"] == "open"
    assert len(portfolio.trades) == 2
    # Day 0 signal fills on Day 1 open @ 110 -> 100 shares
    assert portfolio.trades[0].date == dt.date(2024, 1, 3)
    assert portfolio.trades[0].action == "BUY_STOCK"
    assert portfolio.trades[0].price == pytest.approx(110.0)
    assert portfolio.trades[0].quantity == 100
    # Day 1 exit signal fills on Day 2 open @ 100 (absorbs 120->100 overnight gap!)
    assert portfolio.trades[1].date == dt.date(2024, 1, 4)
    assert portfolio.trades[1].action == "SELL_STOCK"
    assert portfolio.trades[1].price == pytest.approx(100.0)
    assert portfolio.trades[1].pnl == pytest.approx(-1000.0)
    assert portfolio.cash == pytest.approx(10_000.0)


def test_next_open_records_close_fallback_when_open_columns_missing():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    data = pd.DataFrame(
        {
            "QQQ": [100.0, 105.0, 110.0],
            "VIX": [18.0, 18.0, 18.0],
            "RFR": [0.0, 0.0, 0.0],
        },
        index=dates,
    )
    engine = BacktestEngine(
        data=data,
        strategy=_ScheduledWeightStrategy({0: {"QQQ": 1.0}, 2: {"CASH": 1.0}}),
        initial_cash=10_500.0,
        execution_timing="next_open",
        slippage_bps=0.0,
        cash_interest_mode="none",
    )
    portfolio = engine.run()
    meta = engine.execution_metadata()

    assert meta["execution_price_source"] == "close_fallback"
    assert meta["pending_order_count"] == 1
    assert portfolio.trades[0].date == dt.date(2024, 1, 3)
    assert portfolio.trades[0].price == pytest.approx(105.0)


def test_delta_rebalance_avoids_liquidating_unchanged_holdings():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    data = pd.DataFrame(
        {
            "QQQ": [100.0, 100.0, 100.0],
            "GLD": [100.0, 100.0, 100.0],
            "VIX": [18.0, 18.0, 18.0],
            "RFR": [0.0, 0.0, 0.0],
        },
        index=dates,
    )
    schedule = {
        0: {"QQQ": 0.20, "GLD": 0.20, "CASH": 0.60},
        1: {"QQQ": 0.50, "GLD": 0.20, "CASH": 0.30},
    }

    delta_engine = BacktestEngine(
        data=data,
        strategy=_ScheduledWeightStrategy(schedule),
        initial_cash=100_000.0,
        execution_timing="same_close",
        slippage_bps=10.0,
        cash_interest_mode="none",
        delta_rebalance=True,
    )
    delta_port = delta_engine.run()

    full_engine = BacktestEngine(
        data=data,
        strategy=_ScheduledWeightStrategy(schedule),
        initial_cash=100_000.0,
        execution_timing="same_close",
        slippage_bps=10.0,
        cash_interest_mode="none",
        delta_rebalance=False,
    )
    full_port = full_engine.run()

    delta_gld_sells = [t for t in delta_port.trades if t.ticker == "GLD" and t.action == "SELL_STOCK"]
    full_gld_sells = [t for t in full_port.trades if t.ticker == "GLD" and t.action == "SELL_STOCK"]

    assert len(delta_gld_sells) == 0
    assert len(full_gld_sells) == 1
    assert delta_port.total_slippage < full_port.total_slippage
    assert delta_port.total_traded_notional < full_port.total_traded_notional


def test_slippage_and_commission_keep_cash_non_negative_and_exact_pnl():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    data = pd.DataFrame(
        {
            "QQQ": [100.0, 100.0],
            "VIX": [18.0, 18.0],
            "RFR": [0.0, 0.0],
        },
        index=dates,
    )
    engine = BacktestEngine(
        data=data,
        strategy=_ScheduledWeightStrategy({0: {"QQQ": 1.0}, 1: {"CASH": 1.0}}),
        initial_cash=10_000.0,
        execution_timing="same_close",
        slippage_bps=10.0,
        commission_bps=5.0,
        min_commission=1.0,
        cash_interest_mode="none",
    )
    portfolio = engine.run()

    assert portfolio.cash >= 0.0
    assert len(portfolio.trades) == 2
    buy_trade, sell_trade = portfolio.trades
    assert buy_trade.price == pytest.approx(100.10)
    assert sell_trade.price == pytest.approx(99.90)
    # Realized PnL must reconcile exactly with cash change on round-trip
    assert sell_trade.pnl == pytest.approx(portfolio.cash - 10_000.0)
    assert portfolio.total_slippage > 0.0
    assert portfolio.total_commission > 0.0


def test_cash_interest_accrues_causally_using_previous_rfr():
    # Friday -> Monday = 3 calendar days
    dates = pd.DatetimeIndex(["2024-01-05", "2024-01-08"])
    data = pd.DataFrame(
        {
            "QQQ": [100.0, 100.0],
            "VIX": [18.0, 18.0],
            "RFR": [0.0365, 0.10],  # Day 1 RFR must NOT retroactively apply to Fri->Mon
        },
        index=dates,
    )
    engine = BacktestEngine(
        data=data,
        strategy=_ScheduledWeightStrategy({}),
        initial_cash=100_000.0,
        execution_timing="next_open",
        slippage_bps=0.0,
        cash_interest_mode="rfr",
    )
    portfolio = engine.run()

    expected_interest = 100_000.0 * 0.0365 * (3 / 365.0)
    assert portfolio.total_interest_earned == pytest.approx(expected_interest)
    assert portfolio.cash == pytest.approx(100_000.0 + expected_interest)


def test_sortino_ratio_uses_downside_semideviation_below_rfr():
    # Known daily returns: [+2%, +2%, -1%, -3%] with rfr=0
    daily_rets = np.array([0.02, 0.02, -0.01, -0.03])
    equity_vals = np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + daily_rets)])
    dates = pd.date_range("2024-01-01", periods=len(equity_vals), freq="B")
    equity = pd.Series(equity_vals, index=dates)

    # True downside semi-deviation over ALL N=4 observations: sqrt((0 + 0 + 0.01^2 + 0.03^2) / 4)
    # mean excess = 0 -> use positive mean example to test ratio value directly
    daily_rets2 = np.array([0.03, 0.02, 0.01, -0.02])
    eq2 = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + daily_rets2)]), index=dates)
    expected_downside_dev = np.sqrt(np.mean(np.minimum(daily_rets2, 0.0) ** 2))
    expected_sortino = np.sqrt(252) * np.mean(daily_rets2) / expected_downside_dev

    assert sortino_ratio(equity, rfr=0.0) == pytest.approx(0.0)
    assert sortino_ratio(eq2, rfr=0.0) == pytest.approx(expected_sortino)


def test_run_backtest_populates_execution_and_friction_audit_metrics():
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    qqq = np.linspace(100.0, 120.0, len(dates))
    data = pd.DataFrame(
        {
            "QQQ": qqq,
            "QQQ__open": qqq * 0.999,
            "QLD": np.linspace(50.0, 70.0, len(dates)),
            "QLD__open": np.linspace(50.0, 70.0, len(dates)) * 0.999,
            "GLD": np.linspace(180.0, 185.0, len(dates)),
            "GLD__open": np.linspace(180.0, 185.0, len(dates)) * 0.999,
            "SOXX": np.linspace(500.0, 560.0, len(dates)),
            "SOXX__open": np.linspace(500.0, 560.0, len(dates)) * 0.999,
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )
    res = run_backtest(
        BacktestRequest(
            strategy_key="hydra_v6",
            data=data,
            initial_cash=100_000.0,
            execution_timing="next_open",
            slippage_bps=5.0,
            commission_bps=1.0,
            cash_interest_mode="rfr",
        )
    )

    assert res.metrics["execution_timing"] == "next_open"
    assert res.metrics["execution_price_source"] == "open"
    assert res.metrics["total_friction_cost"] > 0.0
    assert res.metrics["total_interest_earned"] > 0.0
    assert res.metrics["annual_turnover"] > 0.0
    assert res.metrics["rebalance_count"] >= 1
