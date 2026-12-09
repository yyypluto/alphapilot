import numpy as np
import pandas as pd

from backtesting.canary import calculate_canary_timeline, calculate_switch_comparison


def _make_close(values, start="2024-01-01"):
    idx = pd.date_range(start=start, periods=len(values), freq="B")
    return pd.Series(values, index=idx, dtype=float)


def test_canary_timeline_marks_fast_event_and_confirmation_date():
    values = [100.0] * 220 + [110.0, 109.0, 108.0, 104.0, 99.0, 98.0, 99.0]
    timeline = calculate_canary_timeline(_make_close(values))

    canary_dates = timeline.index[timeline["CanaryEvent"]]
    confirmed_dates = timeline.index[timeline["ConfirmedCanaryEvent"]]

    assert len(canary_dates) == 1
    assert len(confirmed_dates) == 1
    assert canary_dates[0] == timeline.index[223]
    assert confirmed_dates[0] == timeline.index[225]
    assert int(timeline.loc[canary_dates[0], "DaysTo5Pct"]) == 3


def test_canary_timeline_marks_slow_dip_as_buy_the_dip():
    values = [100.0] * 220 + [110.0] + list(np.linspace(109.8, 104.0, 20))
    timeline = calculate_canary_timeline(_make_close(values))

    buy_dip_dates = timeline.index[timeline["BuyTheDipEvent"]]

    assert len(buy_dip_dates) == 1
    assert not bool(timeline.loc[buy_dip_dates[0], "CanaryEvent"])
    assert int(timeline.loc[buy_dip_dates[0], "DaysTo5Pct"]) > 15


def test_switch_comparison_returns_expected_summary_rows():
    qqq_values = [100.0] * 220 + [110.0, 111.0, 110.5, 109.0, 109.2, 108.8, 108.5, 108.2, 108.0]
    soxx_values = [100.0] * 220 + [120.0, 121.0, 118.0, 114.0, 112.0, 111.0, 110.0, 109.0, 108.0]

    qqq = pd.DataFrame({"Close": _make_close(qqq_values)})
    soxx = pd.DataFrame({"Close": _make_close(soxx_values)})

    signals, summary = calculate_switch_comparison(qqq, soxx)

    assert not signals.empty
    assert list(summary.index) == [
        "Drawdown Defense",
        "Drawdown Escape",
        "Canary Defense",
        "Canary Escape",
    ]
    assert int(summary.loc["Drawdown Defense", "samples"]) >= 1
    assert int(summary.loc["Canary Defense", "samples"]) >= 1
