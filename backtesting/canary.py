from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROLLING_HIGH_WINDOW = 252
CANARY_DAYS = 15
CONFIRM_WINDOW = 42
DEFAULT_DRAWDOWN_LOOKBACK = 60

DRAWDOWN_HORIZONS = {
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "12m": 252,
}

RETURN_HORIZONS = {
    "10d": 10,
    "21d": 21,
    "42d": 42,
}


def _future_return(close: pd.Series, idx: int, horizon: int) -> float:
    if idx + horizon >= len(close):
        return np.nan
    return float(close.iloc[idx + horizon] / close.iloc[idx] - 1.0)


def _future_max_drawdown(close: pd.Series, idx: int, horizon: int) -> float:
    if idx + horizon >= len(close):
        return np.nan
    future = close.iloc[idx + 1 : idx + horizon + 1]
    if future.empty:
        return np.nan
    return float(future.min() / close.iloc[idx] - 1.0)


def calculate_canary_timeline(
    close: pd.Series,
    rolling_high_window: int = ROLLING_HIGH_WINDOW,
    canary_days: int = CANARY_DAYS,
    confirm_window: int = CONFIRM_WINDOW,
) -> pd.DataFrame:
    close = close.dropna().astype(float)
    if close.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=close.index)
    out["Close"] = close
    out["SMA50"] = close.rolling(50).mean()
    out["SMA200"] = close.rolling(200).mean()
    out["RollingHigh52W"] = close.rolling(rolling_high_window, min_periods=1).max()
    out["Drawdown52W"] = close / out["RollingHigh52W"] - 1.0
    out["BelowSMA200"] = close < out["SMA200"]

    out["AnchorDate"] = pd.NaT
    out["AnchorPrice"] = np.nan
    out["DaysFromHigh"] = np.nan
    out["InUptrend"] = False
    out["FivePctEvent"] = False
    out["CanaryEvent"] = False
    out["CanaryActive"] = False
    out["BuyTheDipEvent"] = False
    out["ConfirmedCanaryEvent"] = False
    out["EventId"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["ConfirmedEventId"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["DaysTo5Pct"] = np.nan

    values = close.to_numpy(dtype=float)
    sma50 = out["SMA50"].to_numpy(dtype=float)
    sma200 = out["SMA200"].to_numpy(dtype=float)
    rolling_high = out["RollingHigh52W"].to_numpy(dtype=float)

    anchor_idx = 0
    anchor_price = values[0]
    first_decline_seen = False
    active_event_id = None
    event_counter = 0
    confirm_deadline_idx = None
    confirmed_emitted = False
    active_event_is_canary = False

    for idx in range(len(close)):
        price = values[idx]
        is_new_52w_high = np.isclose(price, rolling_high[idx])

        # Only a fresh 52-week high resets the episode; this matches the paper's
        # "from the 52-week high" framing and avoids duplicating the same decline
        # when an old high simply rolls out of the window.
        if idx == 0 or is_new_52w_high:
            anchor_idx = idx
            anchor_price = price
            first_decline_seen = False
            active_event_id = None
            confirm_deadline_idx = None
            confirmed_emitted = False
            active_event_is_canary = False

        event_date = close.index[idx]
        out.at[event_date, "AnchorDate"] = close.index[anchor_idx]
        out.at[event_date, "AnchorPrice"] = anchor_price
        out.at[event_date, "DaysFromHigh"] = idx - anchor_idx
        if active_event_id is not None:
            out.at[event_date, "EventId"] = active_event_id
        if (
            active_event_is_canary
            and anchor_price > 0
            and (idx - anchor_idx) <= canary_days
            and (price / anchor_price - 1.0) <= -0.05
        ):
            out.at[event_date, "CanaryActive"] = True

        if (not first_decline_seen) and anchor_price > 0:
            drawdown = price / anchor_price - 1.0
            if drawdown <= -0.05:
                first_decline_seen = True
                event_counter += 1
                active_event_id = event_counter
                out.at[event_date, "EventId"] = active_event_id
                out.at[event_date, "FivePctEvent"] = True

                days_to_5pct = idx - anchor_idx
                out.at[event_date, "DaysTo5Pct"] = days_to_5pct

                in_uptrend = (
                    pd.notna(sma50[idx])
                    and pd.notna(sma200[idx])
                    and float(sma50[idx]) > float(sma200[idx])
                )
                out.at[event_date, "InUptrend"] = bool(in_uptrend)

                if days_to_5pct <= canary_days:
                    active_event_is_canary = True
                    out.at[event_date, "CanaryEvent"] = True
                    out.at[event_date, "CanaryActive"] = True
                    confirm_deadline_idx = min(len(close) - 1, idx + confirm_window)
                else:
                    active_event_is_canary = False
                    out.at[event_date, "BuyTheDipEvent"] = bool(in_uptrend)
                    confirm_deadline_idx = None

        if (
            active_event_id is not None
            and confirm_deadline_idx is not None
            and not confirmed_emitted
            and idx > 0
            and idx <= confirm_deadline_idx
        ):
            below_today = bool(out["BelowSMA200"].iat[idx]) if pd.notna(out["BelowSMA200"].iat[idx]) else False
            below_prev = bool(out["BelowSMA200"].iat[idx - 1]) if pd.notna(out["BelowSMA200"].iat[idx - 1]) else False
            if below_today and below_prev:
                out.at[event_date, "ConfirmedCanaryEvent"] = True
                out.at[event_date, "ConfirmedEventId"] = active_event_id
                confirmed_emitted = True

    return out


def build_event_table(
    close: pd.Series,
    rolling_high_window: int = ROLLING_HIGH_WINDOW,
    canary_days: int = CANARY_DAYS,
    confirm_window: int = CONFIRM_WINDOW,
) -> pd.DataFrame:
    timeline = calculate_canary_timeline(
        close,
        rolling_high_window=rolling_high_window,
        canary_days=canary_days,
        confirm_window=confirm_window,
    )
    if timeline.empty:
        return pd.DataFrame()

    records = []
    position_map = {ts: pos for pos, ts in enumerate(timeline.index)}
    confirmed_ids = set(
        timeline.loc[timeline["ConfirmedCanaryEvent"], "ConfirmedEventId"]
        .dropna()
        .astype(int)
        .tolist()
    )
    confirmation_dates = (
        timeline.loc[timeline["ConfirmedCanaryEvent"], "ConfirmedEventId"]
        .dropna()
        .astype(int)
    )
    confirmed_date_by_event = {
        event_id: date for date, event_id in confirmation_dates.items()
    }

    for event_date, row in timeline.loc[timeline["FivePctEvent"]].iterrows():
        idx = position_map[event_date]
        event_id = int(row["EventId"])
        is_canary = bool(row["CanaryEvent"])
        confirmed_date = confirmed_date_by_event.get(event_id, pd.NaT)

        record = {
            "date": event_date,
            "close": float(row["Close"]),
            "high_date": row["AnchorDate"],
            "high_price": float(row["AnchorPrice"]),
            "days_to_5pct": int(row["DaysTo5Pct"]),
            "is_canary": is_canary,
            "confirmed_canary": bool(is_canary and event_id in confirmed_ids),
            "confirmed_date": confirmed_date,
            "in_uptrend": bool(row["InUptrend"]),
            "buy_the_dip": bool(row["BuyTheDipEvent"]),
        }

        for label, horizon in DRAWDOWN_HORIZONS.items():
            record[f"dd_{label}"] = _future_max_drawdown(timeline["Close"], idx, horizon)

        for label, horizon in RETURN_HORIZONS.items():
            record[f"ret_{label}"] = _future_return(timeline["Close"], idx, horizon)

        records.append(record)

    return pd.DataFrame.from_records(records)


def summarize_drawdowns(events: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "All 5% Declines": events,
        "5% Canary": events[events["is_canary"]],
        "Confirmed 5% Canary": events[events["confirmed_canary"]],
    }

    rows = []
    for name, group in groups.items():
        row = {"group": name, "samples": int(len(group))}
        for label in DRAWDOWN_HORIZONS:
            column = f"dd_{label}"
            row[f"{label}_avg_dd"] = group[column].mean()
            row[f"{label}_median_dd"] = group[column].median()
        rows.append(row)

    return pd.DataFrame(rows).set_index("group")


def summarize_buy_the_dip(events: pd.DataFrame) -> pd.DataFrame:
    in_uptrend = events[events["in_uptrend"]]
    groups = {
        "Buy The Dip": events[events["buy_the_dip"]],
        "All 5% Declines In Uptrend": in_uptrend,
    }

    rows = []
    for name, group in groups.items():
        row = {"group": name, "samples": int(len(group))}
        for label in RETURN_HORIZONS:
            column = f"ret_{label}"
            series = group[column].dropna()
            row[f"{label}_hit_rate"] = float((series > 0).mean()) if not series.empty else np.nan
            row[f"{label}_median_ret"] = series.median() if not series.empty else np.nan
        rows.append(row)

    return pd.DataFrame(rows).set_index("group")


def calculate_drawdown_state_frame(
    qqq_close: pd.Series,
    soxx_close: pd.Series,
    lookback: int = DEFAULT_DRAWDOWN_LOOKBACK,
) -> pd.DataFrame:
    common_index = qqq_close.dropna().index.intersection(soxx_close.dropna().index)
    if common_index.empty:
        return pd.DataFrame()

    frame = pd.DataFrame(index=common_index)
    frame["QQQ_Close"] = qqq_close.loc[common_index].astype(float)
    frame["SOXX_Close"] = soxx_close.loc[common_index].astype(float)
    frame["QQQ_MA200"] = frame["QQQ_Close"].rolling(200).mean()
    frame["QQQ_DD_60"] = frame["QQQ_Close"] / frame["QQQ_Close"].rolling(lookback, min_periods=1).max() - 1.0
    frame["SOXX_DD_60"] = frame["SOXX_Close"] / frame["SOXX_Close"].rolling(lookback, min_periods=1).max() - 1.0

    frame["State"] = 0
    escape = (frame["QQQ_Close"] < frame["QQQ_MA200"]) | (
        (frame["QQQ_DD_60"] > -0.04) & (frame["SOXX_DD_60"] < -0.10)
    )
    defense = (frame["QQQ_DD_60"] < -0.04) | (
        (frame["QQQ_DD_60"] > -0.02) & (frame["SOXX_DD_60"] < -0.05)
    )
    frame.loc[defense, "State"] = 1
    frame.loc[escape, "State"] = 2

    prev_state = frame["State"].shift(1).fillna(0)
    frame["DefenseSwitch"] = (frame["State"] == 1) & (prev_state < 1)
    frame["EscapeSwitch"] = (frame["State"] == 2) & (prev_state < 2)

    return frame


def _future_dd_summary(close: pd.Series, event_mask: pd.Series) -> Dict[str, float]:
    rows = {
        "samples": int(event_mask.fillna(False).sum()),
    }
    positions = {ts: pos for pos, ts in enumerate(close.index)}
    event_dates = close.index[event_mask.fillna(False)]

    for label, horizon in {"1m": 21, "3m": 63, "6m": 126}.items():
        values = [
            _future_max_drawdown(close, positions[event_date], horizon)
            for event_date in event_dates
        ]
        series = pd.Series(values, dtype=float).dropna()
        rows[f"{label}_median_dd"] = series.median() if not series.empty else np.nan
        rows[f"{label}_avg_dd"] = series.mean() if not series.empty else np.nan
    return rows


def calculate_switch_comparison(
    qqq_df: pd.DataFrame,
    soxx_df: pd.DataFrame,
    drawdown_lookback: int = DEFAULT_DRAWDOWN_LOOKBACK,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if qqq_df is None or soxx_df is None:
        return pd.DataFrame(), pd.DataFrame()
    if qqq_df.empty or soxx_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    if "Close" not in qqq_df.columns or "Close" not in soxx_df.columns:
        return pd.DataFrame(), pd.DataFrame()

    qqq_timeline = calculate_canary_timeline(qqq_df["Close"])
    soxx_timeline = calculate_canary_timeline(soxx_df["Close"])
    drawdown_frame = calculate_drawdown_state_frame(qqq_df["Close"], soxx_df["Close"], lookback=drawdown_lookback)

    if qqq_timeline.empty or soxx_timeline.empty or drawdown_frame.empty:
        return pd.DataFrame(), pd.DataFrame()

    common_index = (
        qqq_timeline.index.intersection(soxx_timeline.index).intersection(drawdown_frame.index)
    )
    if common_index.empty:
        return pd.DataFrame(), pd.DataFrame()

    qqq_timeline = qqq_timeline.loc[common_index]
    soxx_timeline = soxx_timeline.loc[common_index]
    drawdown_frame = drawdown_frame.loc[common_index]

    signals = pd.DataFrame(index=common_index)
    signals["QQQ_Close"] = drawdown_frame["QQQ_Close"]
    signals["QQQ_MA200"] = drawdown_frame["QQQ_MA200"]
    signals["QQQ_DD_60"] = drawdown_frame["QQQ_DD_60"]
    signals["SOXX_DD_60"] = drawdown_frame["SOXX_DD_60"]
    signals["DrawdownDefenseSwitch"] = drawdown_frame["DefenseSwitch"]
    signals["DrawdownEscapeSwitch"] = drawdown_frame["EscapeSwitch"]
    signals["QQQ_CanaryEvent"] = qqq_timeline["CanaryEvent"]
    signals["QQQ_ConfirmedCanaryEvent"] = qqq_timeline["ConfirmedCanaryEvent"]
    signals["SOXX_CanaryEvent"] = soxx_timeline["CanaryEvent"]
    signals["SOXX_ConfirmedCanaryEvent"] = soxx_timeline["ConfirmedCanaryEvent"]
    signals["CanaryDefenseSwitch"] = signals["QQQ_CanaryEvent"] | signals["SOXX_CanaryEvent"]
    signals["CanaryEscapeSwitch"] = (
        signals["QQQ_ConfirmedCanaryEvent"] | signals["SOXX_ConfirmedCanaryEvent"]
    )

    summary_rows = []
    for name, mask in {
        "Drawdown Defense": signals["DrawdownDefenseSwitch"],
        "Drawdown Escape": signals["DrawdownEscapeSwitch"],
        "Canary Defense": signals["CanaryDefenseSwitch"],
        "Canary Escape": signals["CanaryEscapeSwitch"],
    }.items():
        row = {"signal": name}
        row.update(_future_dd_summary(signals["QQQ_Close"], mask))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).set_index("signal")
    return signals, summary
