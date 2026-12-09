import numpy as np
import pandas as pd

from backtesting import data as bt_data
from backtesting.models import BacktestRequest
from backtesting.service import list_backends, run_backtest
from backtesting.strategies.hydra_v6 import HydraV6Strategy


def test_run_backtest_with_injected_data():
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    data = pd.DataFrame(
        {
            "QQQ": np.linspace(400.0, 460.0, len(dates)),
            "QLD": np.linspace(80.0, 105.0, len(dates)),
            "GLD": np.linspace(180.0, 190.0, len(dates)),
            "SOXX": np.linspace(520.0, 610.0, len(dates)),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="hydra_v6",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.backend == "legacy"
    assert result.strategy_key == "hydra_v6"
    assert result.strategy_name == "Hydra V6 ETF Rotation"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty
    assert "cagr" in result.metrics


def test_run_backtest_with_hydra_v7_injected_data():
    dates = pd.date_range("2024-01-01", periods=260, freq="B")
    qqq = np.concatenate([np.linspace(100.0, 150.0, 220), np.linspace(149.8, 142.0, 40)])
    qqq_series = pd.Series(qqq, index=dates)
    qld = 60.0 * (1 + qqq_series.pct_change().fillna(0) * 2.0).cumprod()
    data = pd.DataFrame(
        {
            "QQQ": qqq_series.values,
            "QLD": qld.values,
            "GLD": np.linspace(180.0, 185.0, len(dates)),
            "SOXX": np.linspace(520.0, 610.0, len(dates)),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="hydra_v7",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.backend == "legacy"
    assert result.strategy_key == "hydra_v7"
    assert result.strategy_name == "Hydra V7 Canary Defense"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty
    assert "cagr" in result.metrics


def test_list_backends_marks_legacy_available():
    backends = list_backends()

    assert backends["legacy"] is True
    assert "lean" in backends


def test_run_backtest_with_custom_buy_and_hold_ticker():
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    data = pd.DataFrame(
        {
            "600000.SH": np.linspace(10.0, 12.0, len(dates)),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.03),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="buy_and_hold_custom",
            ticker_override="600000.SH",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.strategy_key == "buy_and_hold_custom"
    assert not result.equity.empty
    assert result.benchmark_equity.empty
    assert result.benchmark_ticker is None


def test_hydra_v7_stays_in_attack_on_slow_drawdown():
    dates = pd.date_range("2024-01-01", periods=260, freq="B")
    qqq = np.concatenate([np.linspace(100.0, 150.0, 220), np.linspace(149.8, 142.0, 40)])
    qqq_series = pd.Series(qqq, index=dates)
    qld = 60.0 * (1 + qqq_series.pct_change().fillna(0) * 2.0).cumprod()
    data = pd.DataFrame(
        {
            "QQQ": qqq_series.values,
            "QLD": qld.values,
            "GLD": np.linspace(180.0, 185.0, len(dates)),
            "SOXX": np.linspace(520.0, 610.0, len(dates)),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    v6 = run_backtest(BacktestRequest(strategy_key="hydra_v6", data=data, initial_cash=100_000.0))
    v7 = run_backtest(BacktestRequest(strategy_key="hydra_v7", data=data, initial_cash=100_000.0))

    assert "QQQ" in v6.raw_portfolio.stock_positions
    assert "QLD" in v7.raw_portfolio.stock_positions
    assert v6.raw_portfolio.stock_positions["QQQ"].shares > 0
    assert v7.raw_portfolio.stock_positions["QLD"].shares > 0


def test_hydra_v7_reuses_hydra_v6_cache_name(monkeypatch):
    captured = {}
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    data = pd.DataFrame(
        {
            "QQQ": np.linspace(400.0, 430.0, len(dates)),
            "QLD": np.linspace(80.0, 92.0, len(dates)),
            "GLD": np.linspace(180.0, 184.0, len(dates)),
            "SOXX": np.linspace(520.0, 560.0, len(dates)),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    def _fake_fetch_backtest_data(*, tickers, years, cache_name, provider, force_refresh):
        captured["cache_name"] = cache_name
        return data

    monkeypatch.setattr(bt_data, "fetch_backtest_data", _fake_fetch_backtest_data)

    run_backtest(BacktestRequest(strategy_key="hydra_v7", years=5))

    assert captured["cache_name"] == "bt_hydra_v6"


def test_hydra_v8_reuses_hydra_v6_cache_name(monkeypatch):
    captured = {}
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    data = pd.DataFrame(
        {
            "QQQ": np.linspace(400.0, 430.0, len(dates)),
            "QLD": np.linspace(80.0, 92.0, len(dates)),
            "GLD": np.linspace(180.0, 184.0, len(dates)),
            "SOXX": np.linspace(520.0, 560.0, len(dates)),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    def _fake_fetch_backtest_data(*, tickers, years, cache_name, provider, force_refresh):
        captured["cache_name"] = cache_name
        return data

    monkeypatch.setattr(bt_data, "fetch_backtest_data", _fake_fetch_backtest_data)

    run_backtest(BacktestRequest(strategy_key="hydra_v8", years=5))

    assert captured["cache_name"] == "bt_hydra_v6"


def test_hydra_v6_uses_deepest_ladder_allocation():
    strategy = HydraV6Strategy()

    target = strategy._compute_allocation(state=2, dd_qqq=-0.35)

    assert target == {"QQQ": 0.80, "GLD": 0.20}


def test_hydra_v6_rebalances_inside_escape_when_drawdown_deepens():
    dates = pd.date_range("2024-01-01", periods=235, freq="B")
    qqq = np.concatenate(
        [
            np.full(220, 100.0),
            np.array([90.0, 86.0, 79.0, 69.0, 68.0, 67.0, 66.0, 65.0, 64.0, 63.0, 62.0, 61.0, 60.0, 59.0, 58.0]),
        ]
    )
    qqq_series = pd.Series(qqq, index=dates)
    qld = 60.0 * (1 + qqq_series.pct_change().fillna(0) * 2.0).cumprod()
    data = pd.DataFrame(
        {
            "QQQ": qqq_series.values,
            "QLD": qld.values,
            "GLD": np.linspace(180.0, 184.0, len(dates)),
            "SOXX": np.full(len(dates), 520.0),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="hydra_v6",
            data=data,
            initial_cash=100_000.0,
        )
    )

    portfolio = result.raw_portfolio
    last_prices = {
        "QQQ": float(data.iloc[-1]["QQQ"]),
        "GLD": float(data.iloc[-1]["GLD"]),
    }
    nav = portfolio.nav(last_prices, 0.04, {}, dates[-1].date())
    qqq_value = portfolio.stock_positions["QQQ"].shares * last_prices["QQQ"]
    gld_value = portfolio.stock_positions["GLD"].shares * last_prices["GLD"]

    assert qqq_value / nav > 0.70
    assert 0.15 < gld_value / nav < 0.25


def test_pmcc_scales_contracts_with_capital_budget():
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    data = pd.DataFrame(
        {
            "QQQ": np.linspace(100.0, 118.0, len(dates)),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="pmcc",
            data=data,
            initial_cash=100_000.0,
        )
    )

    buy_call_trades = [trade for trade in result.trades if trade.action == "BUY_CALL"]
    assert buy_call_trades
    assert max(trade.quantity for trade in buy_call_trades) > 1


def test_run_backtest_with_leaps_only_injected_data():
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    data = pd.DataFrame(
        {
            "QQQ": np.linspace(100.0, 118.0, len(dates)),
            "VIX": np.full(len(dates), 20.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="leaps_call",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.strategy_name == "LEAPS Call Only"
    assert not result.equity.empty
    assert any(trade.action == "BUY_CALL" for trade in result.trades)
    assert not any(trade.action == "SELL_CALL" for trade in result.trades)
    assert all(position.quantity > 0 for position in result.raw_portfolio.option_positions)


def test_run_backtest_with_hydra_v8_injected_data():
    dates = pd.date_range("2024-01-01", periods=260, freq="B")
    qqq = np.linspace(100.0, 160.0, len(dates))
    qqq_series = pd.Series(qqq, index=dates)
    data = pd.DataFrame(
        {
            "QQQ": qqq_series.values,
            "GLD": np.linspace(180.0, 190.0, len(dates)),
            "SOXX": np.linspace(520.0, 700.0, len(dates)),
            "VIX": np.full(len(dates), 18.0),
            "RFR": np.full(len(dates), 0.04),
        },
        index=dates,
    )

    result = run_backtest(
        BacktestRequest(
            strategy_key="hydra_v8",
            data=data,
            initial_cash=100_000.0,
        )
    )

    assert result.backend == "legacy"
    assert result.strategy_name == "Hydra V8 Canary + PMCC"
    assert not result.equity.empty
    assert not result.benchmark_equity.empty
    assert any(trade.action == "BUY_CALL" for trade in result.trades)
    assert any(trade.action == "SELL_CALL" for trade in result.trades)
