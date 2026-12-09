from __future__ import annotations

import argparse

import pandas as pd

from backtesting.canary import (
    build_event_table,
    summarize_buy_the_dip,
    summarize_drawdowns,
)
from backtesting.data import fetch_backtest_data

ROLLING_HIGH_WINDOW = 252
CANARY_DAYS = 15
CONFIRM_WINDOW = 42

def _safe_cache_name(symbol: str) -> str:
    return symbol.lower().replace("^", "idx_").replace(".", "_")


def load_close(symbol: str, years: int, provider: str) -> pd.Series:
    data = fetch_backtest_data(
        tickers=[symbol],
        years=years,
        cache_name=f"canary_{_safe_cache_name(symbol)}",
        provider=provider,
    )
    return data[symbol].dropna().astype(float)


def verdict(drawdowns: pd.DataFrame, buy_dip: pd.DataFrame) -> str:
    canary_worse = (
        drawdowns.loc["5% Canary", "6m_median_dd"]
        < drawdowns.loc["All 5% Declines", "6m_median_dd"]
    )
    confirmed_worse = (
        drawdowns.loc["Confirmed 5% Canary", "6m_median_dd"]
        < drawdowns.loc["5% Canary", "6m_median_dd"]
    )
    dip_better = (
        buy_dip.loc["Buy The Dip", "42d_hit_rate"]
        > buy_dip.loc["All 5% Declines In Uptrend", "42d_hit_rate"]
        and buy_dip.loc["Buy The Dip", "42d_median_ret"]
        > buy_dip.loc["All 5% Declines In Uptrend", "42d_median_ret"]
    )

    if canary_worse and dip_better:
        if confirmed_worse:
            return "整体符合论文方向：急跌 5% 更危险，慢跌且处于上升趋势时更适合抄底。"
        return "大体符合论文方向，但 Confirmed Canary 的增量优势不够强。"
    if canary_worse:
        return "只验证了“急跌没好货”，但慢跌抄底优势不明显。"
    return "纳斯达克样本没有明显复现论文的核心关系。"


def _fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "nan"
    return f"{value * 100:.2f}%"


def print_summary(symbol: str, close: pd.Series, events: pd.DataFrame) -> None:
    drawdowns = summarize_drawdowns(events)
    buy_dip = summarize_buy_the_dip(events)

    print("=" * 80)
    print(f"{symbol} | rows={len(close)} | range={close.index.min().date()} -> {close.index.max().date()}")
    print("-" * 80)
    print("Drawdown summary:")
    print(drawdowns.to_string(float_format=lambda x: f"{x:,.4f}"))
    print("-" * 80)
    print("Buy-the-dip summary:")
    print(buy_dip.to_string(float_format=lambda x: f"{x:,.4f}"))
    print("-" * 80)
    print("Verdict:")
    print(verdict(drawdowns, buy_dip))
    print("-" * 80)

    if not events.empty:
        latest = events.iloc[-1]
        print(
            "Latest event:",
            {
                "date": str(pd.Timestamp(latest["date"]).date()),
                "days_to_5pct": int(latest["days_to_5pct"]),
                "is_canary": bool(latest["is_canary"]),
                "confirmed_canary": bool(latest["confirmed_canary"]),
                "buy_the_dip": bool(latest["buy_the_dip"]),
                "42d_return": _fmt_pct(latest["ret_42d"]),
                "6m_drawdown": _fmt_pct(latest["dd_6m"]),
            },
        )
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Andrew Thrasher's 5% Canary logic on another symbol.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["^IXIC", "QQQ"],
        help="Symbols to test (default: ^IXIC QQQ)",
    )
    parser.add_argument("--years", type=int, default=40, help="History window in years")
    parser.add_argument(
        "--provider",
        choices=["auto", "yfinance", "tickflow", "akshare"],
        default="auto",
        help="Data provider for price history",
    )
    args = parser.parse_args()

    for symbol in args.symbols:
        close = load_close(symbol, years=args.years, provider=args.provider)
        events = build_event_table(
            close,
            rolling_high_window=ROLLING_HIGH_WINDOW,
            canary_days=CANARY_DAYS,
            confirm_window=CONFIRM_WINDOW,
        )
        print_summary(symbol, close, events)


if __name__ == "__main__":
    main()
