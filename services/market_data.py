"""
Unified market data access layer.

Centralises all yfinance calls so portfolio_ledger_ui and app.py
share one fetch path with a single cache TTL policy.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd


def fetch_prices(tickers: List[str]) -> Dict[str, float]:
    """
    Fetch latest closing prices for a list of US tickers via yfinance.

    Filters out option contracts (containing spaces), __CASH__, and
    A-share tickers (.SH / .SZ).  Returns {} on any error.
    """
    clean = [
        t for t in tickers
        if t
        and " " not in t
        and t != "__CASH__"
        and not t.endswith((".SH", ".SZ"))
    ]
    if not clean:
        return {}
    try:
        import yfinance as yf

        data = yf.download(
            tickers=" ".join(clean),
            period="5d",
            interval="1d",
            progress=False,
            auto_adjust=False,
            threads=True,
        )
    except Exception:
        return {}

    out: Dict[str, float] = {}
    if data is None or data.empty:
        return out

    try:
        close = data["Close"]
    except Exception:
        return out

    if hasattr(close, "columns"):
        for t in close.columns:
            series = close[t].dropna()
            if not series.empty:
                out[str(t).upper()] = float(series.iloc[-1])
    else:
        series = close.dropna()
        if not series.empty and clean:
            out[clean[0].upper()] = float(series.iloc[-1])
    return out


def fetch_history(tickers: List[str], start_date: str) -> pd.DataFrame:
    """
    Fetch daily Close history from start_date to today.

    Returns a DataFrame indexed by date, one column per ticker (upper-cased).
    Returns empty DataFrame on failure.
    """
    clean = [
        t for t in tickers
        if t
        and " " not in t
        and t != "__CASH__"
        and not t.endswith((".SH", ".SZ"))
    ]
    if not clean:
        return pd.DataFrame()
    try:
        import yfinance as yf

        data = yf.download(
            tickers=" ".join(clean),
            start=start_date,
            end=None,
            progress=False,
            auto_adjust=False,
            threads=True,
        )
    except Exception:
        return pd.DataFrame()

    if data is None or data.empty:
        return pd.DataFrame()

    try:
        close = data["Close"]
    except Exception:
        return pd.DataFrame()

    if hasattr(close, "columns"):
        close.columns = [str(c).upper() for c in close.columns]
    elif clean:
        close = close.to_frame(name=clean[0].upper())

    return close.ffill()
