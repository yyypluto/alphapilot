import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from config import REQUEST_TIMEOUT, YAHOO_USER_AGENT


logger = logging.getLogger(__name__)
_RETRY_DELAYS_SECONDS = (0.25, 0.75)
_FAILED_REFRESH_TTL_SECONDS = 300
_OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
MARKET_DATA_CACHE_DIR = Path(__file__).resolve().parent / "data" / "market_data_cache"
_FAILED_REFRESH_CACHE: Dict[Tuple[str, str], float] = {}


class MarketDataUnavailable(RuntimeError):
    """Raised so Streamlit does not cache a failed ticker lookup."""


def _market_data_cache_path(ticker: str, period: str) -> Path:
    safe_ticker = re.sub(r"[^A-Za-z0-9_.-]+", "_", ticker).strip("_")
    safe_period = re.sub(r"[^A-Za-z0-9_.-]+", "_", period).strip("_")
    return Path(MARKET_DATA_CACHE_DIR) / f"{safe_ticker}_{safe_period}.csv"


def save_market_data_cache(ticker: str, period: str, frame: pd.DataFrame) -> None:
    """Persist one ticker snapshot with an atomic same-directory CSV replace."""
    if frame is None or frame.empty:
        return

    cache_path = _market_data_cache_path(ticker, period)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{cache_path.stem}.",
        suffix=".tmp.csv",
        dir=cache_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            frame.to_csv(handle, index=True, index_label=frame.index.name or "Date")
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _load_market_data_cache(ticker: str, period: str) -> Optional[pd.DataFrame]:
    cache_path = _market_data_cache_path(ticker, period)
    if not cache_path.exists():
        return None

    try:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    except Exception as exc:
        logger.warning("Market data cache read failed for %s: %s", ticker, type(exc).__name__)
        return None

    if df.empty or "Close" not in df.columns:
        return None

    df.index.name = "Date"
    available_cols = [column for column in _OHLCV_COLUMNS if column in df.columns]
    if "Close" not in available_cols:
        return None
    return df.loc[:, ~df.columns.duplicated()]


def _refresh_failure_cache_key(ticker: str, period: str) -> Tuple[str, str]:
    return ticker, period


def _recent_refresh_failure(ticker: str, period: str) -> bool:
    expires_at = _FAILED_REFRESH_CACHE.get(_refresh_failure_cache_key(ticker, period))
    if expires_at is None:
        return False
    if expires_at <= time.time():
        _FAILED_REFRESH_CACHE.pop(_refresh_failure_cache_key(ticker, period), None)
        return False
    return True


def _record_refresh_failure(ticker: str, period: str) -> None:
    _FAILED_REFRESH_CACHE[_refresh_failure_cache_key(ticker, period)] = (
        time.time() + _FAILED_REFRESH_TTL_SECONDS
    )


def _clear_refresh_failure(ticker: str, period: str) -> None:
    _FAILED_REFRESH_CACHE.pop(_refresh_failure_cache_key(ticker, period), None)


def load_cached_stock_data(tickers: List[str], period: str = "2y") -> Dict[str, pd.DataFrame]:
    """Load available ticker snapshots from disk without network access."""
    data: Dict[str, pd.DataFrame] = {}
    for ticker in dict.fromkeys(tickers):
        df = _load_market_data_cache(ticker, period)
        if df is None and ticker == "^VIX" and period == "2y":
            df = _load_market_data_cache(ticker, "6mo")
        if df is not None and not df.empty:
            data[ticker] = _compute_indicators(df.copy())
    return data


def _get_yahoo_session() -> requests.Session:
    """Create a session with Yahoo-friendly headers."""
    session = requests.Session()
    session.headers.update({"User-Agent": YAHOO_USER_AGENT})
    return session


def _get_yahoo_crumb(session: requests.Session) -> Optional[str]:
    """Fetch Yahoo crumb lazily; it can fail on some networks."""
    try:
        resp = session.get(
            "https://query1.finance.yahoo.com/v1/test/getcrumb",
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.text.strip()
        logger.warning("Yahoo crumb request failed with HTTP %s", resp.status_code)
    except Exception as exc:
        logger.warning("Yahoo crumb request failed: %s", type(exc).__name__)
        return None
    return None


def _fetch_from_yahoo_chart_api(
    ticker: str, period: str = "2y", session: Optional[requests.Session] = None, crumb: Optional[str] = None
) -> Optional[pd.DataFrame]:
    session = session or _get_yahoo_session()
    period_map = {"1y": "1y", "2y": "2y", "5y": "5y"}
    range_val = period_map.get(period, "2y")

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {
        "range": range_val,
        "interval": "1d",
        "includePrePost": "false",
    }
    active_crumb = crumb
    if active_crumb:
        params["crumb"] = active_crumb

    for attempt in range(len(_RETRY_DELAYS_SECONDS) + 1):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                data = response.json()
                result = data["chart"]["result"][0]
                timestamps = result["timestamp"]
                quote = result["indicators"]["quote"][0]
                df = pd.DataFrame(
                    {
                        "Open": quote["open"],
                        "High": quote["high"],
                        "Low": quote["low"],
                        "Close": quote["close"],
                        "Volume": quote["volume"],
                    },
                    index=pd.to_datetime(timestamps, unit="s"),
                )
                df.index.name = "Date"
                return df.dropna(subset=["Close"])

            logger.warning(
                "Yahoo chart request failed for %s with HTTP %s (attempt %s)",
                ticker,
                response.status_code,
                attempt + 1,
            )
            if response.status_code == 429 and active_crumb is None:
                active_crumb = _get_yahoo_crumb(session)
                if active_crumb:
                    params["crumb"] = active_crumb
                    continue
        except Exception as exc:
            logger.warning(
                "Yahoo chart request failed for %s: %s (attempt %s)",
                ticker,
                type(exc).__name__,
                attempt + 1,
            )

        if attempt < len(_RETRY_DELAYS_SECONDS):
            time.sleep(_RETRY_DELAYS_SECONDS[attempt])
    return None


def _fetch_from_yfinance(ticker: str, period: str = "2y") -> Optional[pd.DataFrame]:
    """Fallback to yfinance which handles cookies/crumb internally."""
    for attempt in range(len(_RETRY_DELAYS_SECONDS) + 1):
        try:
            df = yf.download(
                ticker,
                period=period,
                interval="1d",
                progress=False,
                auto_adjust=False,
                multi_level_index=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    level_zero = df.columns.get_level_values(0)
                    level_last = df.columns.get_level_values(-1)
                    df = df.copy()
                    if set(_OHLCV_COLUMNS).issubset(set(level_zero)):
                        df.columns = level_zero
                    elif set(_OHLCV_COLUMNS).issubset(set(level_last)):
                        df.columns = level_last

                if set(_OHLCV_COLUMNS).issubset(df.columns):
                    df = df.loc[:, ~df.columns.duplicated()]
                    df.index.name = "Date"
                    return df[_OHLCV_COLUMNS].dropna(subset=["Close"])

                logger.warning("yfinance returned unexpected columns for %s", ticker)
        except Exception as exc:
            logger.warning(
                "yfinance request failed for %s: %s (attempt %s)",
                ticker,
                type(exc).__name__,
                attempt + 1,
            )

        if attempt < len(_RETRY_DELAYS_SECONDS):
            time.sleep(_RETRY_DELAYS_SECONDS[attempt])
    return None


def _compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["SMA_200"] = df["Close"].rolling(window=200).mean()
    df["SMA_20"] = df["Close"].rolling(window=20).mean()

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    exp12 = df["Close"].ewm(span=12, adjust=False).mean()
    exp26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = exp12 - exp26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    df["BB_Middle"] = df["Close"].rolling(window=20).mean()
    df["BB_Std"] = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = df["BB_Middle"] + (2 * df["BB_Std"])
    df["BB_Lower"] = df["BB_Middle"] - (2 * df["BB_Std"])

    df["Dist_MA200_Pct"] = ((df["Close"] - df["SMA_200"]) / df["SMA_200"])
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def _get_cached_stock_data_for_ticker(ticker: str, period: str) -> pd.DataFrame:
    cached = _load_market_data_cache(ticker, period)
    if cached is None or cached.empty:
        raise MarketDataUnavailable(ticker)
    return _compute_indicators(cached.copy())


def _refresh_stock_data_for_ticker(ticker: str, period: str) -> pd.DataFrame:
    if _recent_refresh_failure(ticker, period):
        raise MarketDataUnavailable(ticker)

    session = _get_yahoo_session()
    df = _fetch_from_yahoo_chart_api(ticker, period, session=session)
    if df is None or df.empty:
        df = _fetch_from_yfinance(ticker, period)
    if df is None or df.empty:
        _record_refresh_failure(ticker, period)
        raise MarketDataUnavailable(ticker)
    save_market_data_cache(ticker, period, df)
    _clear_refresh_failure(ticker, period)
    _get_cached_stock_data_for_ticker.clear()
    return _compute_indicators(df.copy())


def _get_stock_data_for_ticker(ticker: str, period: str, force_refresh: bool = False) -> pd.DataFrame:
    """Read the local snapshot by default; explicit refresh always reaches providers."""
    if force_refresh:
        return _refresh_stock_data_for_ticker(ticker, period)
    return _get_cached_stock_data_for_ticker(ticker, period)


def _clear_stock_data_caches() -> None:
    _get_cached_stock_data_for_ticker.clear()
    _FAILED_REFRESH_CACHE.clear()


_get_stock_data_for_ticker.clear = _clear_stock_data_caches


def get_stock_data(
    tickers: List[str], period: str = "2y", force_refresh: bool = False
) -> Dict[str, pd.DataFrame]:
    """Fetch tickers independently so a transient failure is retried next run."""
    data: Dict[str, pd.DataFrame] = {}
    failed: List[str] = []

    for ticker in dict.fromkeys(tickers):
        try:
            data[ticker] = _get_stock_data_for_ticker(ticker, period, force_refresh=force_refresh)
        except MarketDataUnavailable:
            failed.append(ticker)
        except Exception as exc:
            failed.append(ticker)
            logger.warning("Market data processing failed for %s: %s", ticker, type(exc).__name__)

    if failed:
        st.warning(f"以下标的暂时获取失败，刷新时会自动重试：{', '.join(failed)}")

    return data


@st.cache_data(ttl=3600)
def get_fear_and_greed() -> Tuple[Optional[float], str]:
    """
    Fetches CNN Fear & Greed Index with fallback.
    """
    urls = [
        "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
        "https://production.dataviz.cnn.io/index/fearandgreed/current",
    ]
    headers = {
        "User-Agent": YAHOO_USER_AGENT,
        "Accept": "application/json",
        "Referer": "https://www.cnn.com/markets/fear-and-greed",
    }

    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                data = r.json()
                if "fear_and_greed" in data:
                    fng_value = data["fear_and_greed"]["score"]
                    fng_rating = data["fear_and_greed"]["rating"]
                    return float(fng_value), fng_rating
                if "score" in data:
                    return float(data["score"]), data.get("rating", "Unknown")
        except Exception:
            continue

    try:
        alt_url = "https://api.alternative.me/fng/?limit=1"
        r = requests.get(alt_url, headers={"User-Agent": YAHOO_USER_AGENT}, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            if "data" in data and len(data["data"]) > 0:
                fng_value = int(data["data"][0]["value"])
                fng_rating = data["data"][0]["value_classification"]
                return fng_value, fng_rating
    except Exception:
        pass

    return None, "数据获取失败"


def analyze_smh_qqq_rs(stock_data: Dict[str, pd.DataFrame]) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Compute SMH/QQQ relative strength and detect hardware-vs-index divergence.
    Returns (rs_df, signal_str) where rs_df has RS and normalized RS.
    """
    smh_df = stock_data.get("SMH")
    qqq_df = stock_data.get("QQQ")
    if smh_df is None or qqq_df is None:
        return None, "数据不足"

    # Align by date intersection to avoid NaN
    common_index = smh_df.index.intersection(qqq_df.index)
    if len(common_index) < 25:
        return None, "数据不足"

    df = pd.DataFrame(index=common_index)
    df["SMH"] = smh_df.loc[common_index, "Close"]
    df["QQQ"] = qqq_df.loc[common_index, "Close"]
    df["RS"] = df["SMH"] / df["QQQ"]
    df["RS_norm"] = df["RS"] / df["RS"].iloc[0]

    # Divergence detection
    window = 20
    if len(df) <= window:
        return df, "数据不足"

    qqq_last = df["QQQ"].iloc[-1]
    smh_last = df["SMH"].iloc[-1]
    qqq_high_20 = df["QQQ"].iloc[-window - 1 : -1].max()
    smh_high_20 = df["SMH"].iloc[-window - 1 : -1].max()

    qqq_new_high = qqq_last > qqq_high_20
    smh_new_high = smh_last > smh_high_20
    rs_turning_down = df["RS"].diff().tail(3).mean() < 0

    signal = "⚪️ 暂无背离"
    if qqq_new_high and (not smh_new_high) and rs_turning_down:
        signal = "🔴 预警：硬件动能衰竭（顶背离风险）"

    return df, signal


def calculate_divergence_metrics(
    df_qqq: pd.DataFrame,
    df_soxx: pd.DataFrame,
    window: int = 60,
) -> pd.DataFrame:
    """Calculate QQQ vs SOXX drawdown-based divergence metrics.

    Contract:
    - Inputs: two DataFrames with a Date-like index and a "Close" column.
    - Output: a DataFrame aligned on the common index with:
        QQQ_Close, SOXX_Close,
        QQQ_RollingMax, SOXX_RollingMax,
        QQQ_DD, SOXX_DD,
        Divergence_Signal

    Rules:
    - Rolling Max: past `window` rows (trading days) max of Close.
    - Drawdown (DD): (Price - RollingMax) / RollingMax.
    - Signal:
        * QQQ_DD > -0.02 and SOXX_DD < -0.07 => "🔴 严重背离"
        * QQQ_DD > -0.02 and SOXX_DD < -0.04 => "🟠 轻微背离"
        * else => "🟢 趋势健康"
    """

    if df_qqq is None or df_soxx is None:
        return pd.DataFrame()
    if df_qqq.empty or df_soxx.empty:
        return pd.DataFrame()
    if "Close" not in df_qqq.columns or "Close" not in df_soxx.columns:
        return pd.DataFrame()
    if window <= 0:
        raise ValueError("window must be a positive integer")

    common_index = df_qqq.index.intersection(df_soxx.index)
    if common_index.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=common_index)
    out["QQQ_Close"] = pd.to_numeric(df_qqq.loc[common_index, "Close"], errors="coerce")
    out["SOXX_Close"] = pd.to_numeric(df_soxx.loc[common_index, "Close"], errors="coerce")
    out = out.dropna(subset=["QQQ_Close", "SOXX_Close"])
    if out.empty:
        return out

    out["QQQ_RollingMax"] = out["QQQ_Close"].rolling(window=window, min_periods=1).max()
    out["SOXX_RollingMax"] = out["SOXX_Close"].rolling(window=window, min_periods=1).max()

    # Avoid division by zero
    out["QQQ_DD"] = (out["QQQ_Close"] - out["QQQ_RollingMax"]) / out["QQQ_RollingMax"].replace(0, pd.NA)
    out["SOXX_DD"] = (out["SOXX_Close"] - out["SOXX_RollingMax"]) / out["SOXX_RollingMax"].replace(0, pd.NA)

    severe = (out["QQQ_DD"] > -0.02) & (out["SOXX_DD"] < -0.07)
    mild = (out["QQQ_DD"] > -0.02) & (out["SOXX_DD"] < -0.04)

    out["Divergence_Signal"] = "🟢 趋势健康"
    out.loc[mild, "Divergence_Signal"] = "🟠 轻微背离"
    out.loc[severe, "Divergence_Signal"] = "🔴 严重背离"

    return out
