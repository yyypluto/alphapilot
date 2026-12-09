"""
Data fetching layer for the backtesting framework.

Supports pluggable daily-data providers with CSV caching.
"""

import datetime as dt
import os
import time
from pathlib import Path
from typing import Iterable, List, Optional, Union

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

DEFAULT_TICKERS = ["QQQ", "SCHG", "QLD", "GLD", "SOXX"]
VIX_TICKER = "^VIX"
RFR_TICKER = "^IRX"  # 13-week T-bill yield

DEFAULT_FALLBACK_RFR = 0.045  # 4.5% annual
DEFAULT_FALLBACK_VIX = 20.0

AUTO_PROVIDER = "auto"
YFINANCE_PROVIDER = "yfinance"
TICKFLOW_PROVIDER = "tickflow"
AKSHARE_PROVIDER = "akshare"
SUPPORTED_DATA_PROVIDERS = {AUTO_PROVIDER, YFINANCE_PROVIDER, TICKFLOW_PROVIDER, AKSHARE_PROVIDER}
OHLC_AUX_SUFFIXES = ("__open", "__high", "__low", "__volume")


def ohlc_column(ticker: str, field: str) -> str:
    return f"{ticker}__{field.lower()}"


def is_aux_price_column(column: str) -> bool:
    name = str(column)
    return any(name.endswith(suffix) for suffix in OHLC_AUX_SUFFIXES)


def extract_primary_tickers(columns: Iterable[str]) -> List[str]:
    return [
        str(col)
        for col in columns
        if str(col) not in ("VIX", "RFR") and not is_aux_price_column(str(col))
    ]

TICKFLOW_CN_SUFFIXES = {
    "SH",
    "SZ",
    "BJ",
    "SHF",
    "DCE",
    "ZCE",
    "CZCE",
    "CFX",
    "INE",
    "GFE",
    "GFEX",
}


def _import_yfinance():
    try:
        import yfinance as yf  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "需要 yfinance 才能在线下载数据；如果只想用本地缓存，请不要使用 force_refresh。"
        ) from exc
    return yf


def _import_tickflow():
    try:
        from tickflow import TickFlow  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "需要安装 tickflow 才能使用 TickFlow 日频数据；建议执行 `pip install 'tickflow[all]'`。"
        ) from exc
    return TickFlow


def _import_akshare():
    try:
        import akshare as ak  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "需要安装 akshare 才能下载 A 股指数历史；建议执行 `pip install akshare`。"
        ) from exc
    return ak


def _build_tickflow_client():
    TickFlow = _import_tickflow()
    api_key = os.environ.get("TICKFLOW_API_KEY", "").strip()
    if api_key:
        return TickFlow(api_key=api_key), "authenticated"
    return TickFlow.free(), "free"


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    df = df.sort_index()
    return df


def _normalize_tickers(tickers: Optional[List[str]]) -> List[str]:
    if tickers is None:
        tickers = DEFAULT_TICKERS
    normalized = []
    for ticker in tickers:
        text = str(ticker).strip().upper()
        if text:
            normalized.append(text)
    return normalized


def _symbol_suffix(ticker: str) -> str:
    if "." not in ticker:
        return ""
    return ticker.rsplit(".", 1)[-1].upper()


def _symbol_code(ticker: str) -> str:
    if "." not in ticker:
        return str(ticker).strip().upper()
    return ticker.split(".", 1)[0].strip().upper()


def _is_tickflow_symbol(ticker: str) -> bool:
    return _symbol_suffix(ticker) in TICKFLOW_CN_SUFFIXES


def _is_akshare_index_symbol(ticker: str) -> bool:
    code = _symbol_code(ticker)
    suffix = _symbol_suffix(ticker)
    if not (code.isdigit() and len(code) == 6):
        return False
    return (suffix == "SH" and code.startswith("000")) or (
        suffix == "SZ" and code.startswith("399")
    )


def _akshare_index_symbol(ticker: str) -> str:
    suffix = _symbol_suffix(ticker).lower()
    code = _symbol_code(ticker).lower()
    return f"{suffix}{code}"


def _resolve_data_provider(tickers: List[str], provider: str) -> str:
    if provider not in SUPPORTED_DATA_PROVIDERS:
        valid = ", ".join(sorted(SUPPORTED_DATA_PROVIDERS))
        raise ValueError(f"Unknown data provider: {provider}. Valid choices: {valid}")

    if provider == AUTO_PROVIDER:
        if not tickers:
            return YFINANCE_PROVIDER

        akshare_mask = [_is_akshare_index_symbol(ticker) for ticker in tickers]
        if all(akshare_mask):
            return AKSHARE_PROVIDER

        tickflow_mask = [
            _is_tickflow_symbol(ticker) and not _is_akshare_index_symbol(ticker)
            for ticker in tickers
        ]
        if all(tickflow_mask):
            return TICKFLOW_PROVIDER
        if not any(tickflow_mask) and not any(akshare_mask):
            return YFINANCE_PROVIDER
        if any(akshare_mask):
            raise RuntimeError(
                "暂不支持在同一次回测中混合 A 股指数/AkShare 与 ETF/个股/TickFlow 数据。请先分开回测。"
            )
        raise RuntimeError(
            "暂不支持在同一次回测中混合 A 股/TickFlow 与美股/Yahoo 数据。请先分开回测，或显式传入 data。"
        )

    if provider == TICKFLOW_PROVIDER:
        invalid = [
            ticker
            for ticker in tickers
            if not _is_tickflow_symbol(ticker) or _is_akshare_index_symbol(ticker)
        ]
        if invalid:
            invalid_text = ", ".join(invalid)
            raise RuntimeError(
                f"TickFlow provider 当前只支持中国市场代码，以下 ticker 不兼容: {invalid_text}"
            )

    if provider == AKSHARE_PROVIDER:
        invalid = [ticker for ticker in tickers if not _is_akshare_index_symbol(ticker)]
        if invalid:
            invalid_text = ", ".join(invalid)
            raise RuntimeError(
                f"AkShare provider 当前只支持 A 股指数代码，以下 ticker 不兼容: {invalid_text}"
            )

    return provider


def _build_cache_path(
    cache_name: str, years: int, provider: str, include_ohlc: bool = False
) -> Path:
    suffix = "" if provider == YFINANCE_PROVIDER else f"_{provider}"
    ohlc_suffix = "_ohlc" if include_ohlc else ""
    return CACHE_DIR / f"{cache_name}{suffix}{ohlc_suffix}_{years}y.csv"


def _load_cached_frame(cache_path: Path) -> Optional[pd.DataFrame]:
    if not cache_path.exists():
        return None
    try:
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    except Exception:
        return None
    return _ensure_datetime_index(cached)


def _has_required_columns(
    frame: Optional[pd.DataFrame], tickers: List[str], include_ohlc: bool = False
) -> bool:
    if frame is None or frame.empty:
        return False
    required_columns = list(tickers) + ["VIX", "RFR"]
    if include_ohlc:
        required_columns.extend(ohlc_column(ticker, "open") for ticker in tickers)
    return all(column in frame.columns for column in required_columns)


def _cache_is_fresh(frame: Optional[pd.DataFrame], end_date: dt.date, max_age_days: int = 5) -> bool:
    if frame is None or frame.empty:
        return False
    latest = frame.index.max()
    if pd.isna(latest):
        return False
    return (pd.Timestamp(end_date) - latest).days <= max_age_days


def _normalize_tickflow_klines(
    frame: pd.DataFrame, symbol: str, include_ohlc: bool = False
) -> Union[pd.DataFrame, pd.Series]:
    if frame is None or frame.empty:
        raise RuntimeError(f"TickFlow 没有返回 {symbol} 的日线数据")

    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)

    if not isinstance(frame.index, pd.DatetimeIndex):
        date_column = next(
            (column for column in ("trade_date", "date", "datetime", "timestamp", "time") if column in frame.columns),
            None,
        )
        if date_column is None:
            raise ValueError(f"TickFlow 返回的 {symbol} 数据缺少日期列")
        frame = frame.copy()
        frame.index = pd.to_datetime(frame[date_column], errors="coerce")

    frame = _ensure_datetime_index(frame)

    close_column = next((column for column in ("close", "Close") if column in frame.columns), None)
    if close_column is None:
        raise ValueError(f"TickFlow 返回的 {symbol} 数据缺少 close 列")

    close = pd.to_numeric(frame[close_column], errors="coerce").dropna()
    if close.empty:
        raise RuntimeError(f"TickFlow 返回的 {symbol} 收盘价为空")

    close.name = symbol
    if not include_ohlc:
        return close

    out = pd.DataFrame({symbol: close})
    for field, candidates in (
        ("open", ("open", "Open")),
        ("high", ("high", "High")),
        ("low", ("low", "Low")),
    ):
        col = next((c for c in candidates if c in frame.columns), None)
        if col is not None:
            series = pd.to_numeric(frame[col], errors="coerce").reindex(close.index)
            out[ohlc_column(symbol, field)] = series.fillna(close)
        else:
            out[ohlc_column(symbol, field)] = close
    return out


def _normalize_akshare_index_history(
    frame: pd.DataFrame, symbol: str, include_ohlc: bool = False
) -> Union[pd.DataFrame, pd.Series]:
    if frame is None or frame.empty:
        raise RuntimeError(f"AkShare 没有返回 {symbol} 的指数日线数据")

    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)

    if not isinstance(frame.index, pd.DatetimeIndex):
        date_column = next(
            (column for column in ("date", "日期", "trade_date", "时间") if column in frame.columns),
            None,
        )
        if date_column is None:
            raise ValueError(f"AkShare 返回的 {symbol} 数据缺少日期列")
        frame = frame.copy()
        frame.index = pd.to_datetime(frame[date_column], errors="coerce")

    frame = _ensure_datetime_index(frame)

    close_column = next((column for column in ("close", "Close", "收盘") if column in frame.columns), None)
    if close_column is None:
        raise ValueError(f"AkShare 返回的 {symbol} 数据缺少 close/收盘 列")

    close = pd.to_numeric(frame[close_column], errors="coerce").dropna()
    if close.empty:
        raise RuntimeError(f"AkShare 返回的 {symbol} 收盘价为空")

    close.name = symbol
    if not include_ohlc:
        return close

    out = pd.DataFrame({symbol: close})
    for field, candidates in (
        ("open", ("open", "Open", "开盘")),
        ("high", ("high", "High", "最高")),
        ("low", ("low", "Low", "最低")),
    ):
        col = next((c for c in candidates if c in frame.columns), None)
        if col is not None:
            series = pd.to_numeric(frame[col], errors="coerce").reindex(close.index)
            out[ohlc_column(symbol, field)] = series.fillna(close)
        else:
            out[ohlc_column(symbol, field)] = close
    return out


def _extract_yf_field_frame(
    raw: pd.DataFrame, field: str, fallback_ticker: Optional[str] = None
) -> Optional[pd.DataFrame]:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if field not in level0:
            return None
        sub = raw[field]
        if isinstance(sub, pd.Series):
            name = fallback_ticker or str(sub.name)
            return sub.to_frame(name=name)
        return sub.copy()
    if field in raw.columns:
        name = fallback_ticker or field
        return raw[[field]].rename(columns={field: name}).copy()
    return None


def _fetch_backtest_data_yfinance(
    tickers: List[str],
    years: int,
    cache_name: str,
    force_refresh: bool,
    include_ohlc: bool = False,
) -> pd.DataFrame:
    end_date = dt.date.today()
    start_date = dt.date(end_date.year - years, end_date.month, min(end_date.day, 28))
    cache_path = _build_cache_path(cache_name, years, YFINANCE_PROVIDER, include_ohlc=include_ohlc)
    cached = _load_cached_frame(cache_path)

    if (
        not force_refresh
        and _has_required_columns(cached, tickers, include_ohlc=include_ohlc)
        and _cache_is_fresh(cached, end_date)
    ):
        print(f"✅ 使用缓存: {cache_path}")
        return cached

    try:
        yf = _import_yfinance()
    except RuntimeError:
        if cached is not None:
            print(f"⚠️ yfinance 不可用，使用过期缓存: {cache_path}")
            return cached
        raise

    all_tickers = list(tickers) + [VIX_TICKER, RFR_TICKER]
    print(f"📥 下载数据: {all_tickers} ({start_date} → {end_date}) ...")

    last_err = None
    for _ in range(3):
        try:
            raw = yf.download(
                all_tickers,
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                auto_adjust=False,
                progress=True,
            )
            if raw is not None and not raw.empty:
                break
        except Exception as exc:
            last_err = exc
            time.sleep(2)
    else:
        if cached is not None:
            print(f"⚠️ 下载失败，使用过期缓存: {cache_path}")
            return cached
        raise RuntimeError(f"数据下载失败: {last_err}")

    fallback_ticker = tickers[0] if len(tickers) == 1 else None
    adj_close_df = _extract_yf_field_frame(raw, "Adj Close", fallback_ticker=fallback_ticker)
    raw_close_df = _extract_yf_field_frame(raw, "Close", fallback_ticker=fallback_ticker)
    prices = adj_close_df if adj_close_df is not None else raw_close_df
    if prices is None:
        raise ValueError("yfinance 返回数据缺少 Adj Close / Close 列")

    open_df = _extract_yf_field_frame(raw, "Open", fallback_ticker=fallback_ticker) if include_ohlc else None
    high_df = _extract_yf_field_frame(raw, "High", fallback_ticker=fallback_ticker) if include_ohlc else None
    low_df = _extract_yf_field_frame(raw, "Low", fallback_ticker=fallback_ticker) if include_ohlc else None

    out = pd.DataFrame(index=prices.index)

    for ticker in tickers:
        if ticker in prices.columns:
            close_series = pd.to_numeric(prices[ticker], errors="coerce")
            out[ticker] = close_series
            if include_ohlc:
                if adj_close_df is not None and raw_close_df is not None and ticker in raw_close_df.columns:
                    raw_close = pd.to_numeric(raw_close_df[ticker], errors="coerce")
                    adj_factor = (close_series / raw_close).where(raw_close > 0, 1.0)
                    adj_factor = adj_factor.replace([np.inf, -np.inf], 1.0).fillna(1.0)
                else:
                    adj_factor = pd.Series(1.0, index=prices.index)

                for field, source_df in (("open", open_df), ("high", high_df), ("low", low_df)):
                    if source_df is not None and ticker in source_df.columns:
                        adjusted = pd.to_numeric(source_df[ticker], errors="coerce") * adj_factor
                        out[ohlc_column(ticker, field)] = adjusted.fillna(close_series)
                    else:
                        out[ohlc_column(ticker, field)] = close_series
        else:
            print(f"⚠️ {ticker} 数据缺失，跳过")

    if VIX_TICKER in prices.columns:
        out["VIX"] = prices[VIX_TICKER]
    elif "^VIX" in prices.columns:
        out["VIX"] = prices["^VIX"]
    else:
        print(f"⚠️ VIX 数据缺失，使用默认值 {DEFAULT_FALLBACK_VIX}")
        out["VIX"] = DEFAULT_FALLBACK_VIX

    if RFR_TICKER in prices.columns:
        out["RFR"] = prices[RFR_TICKER] / 100.0
    elif "^IRX" in prices.columns:
        out["RFR"] = prices["^IRX"] / 100.0
    else:
        out["RFR"] = DEFAULT_FALLBACK_RFR

    out = _ensure_datetime_index(out)
    out = out.ffill().dropna(how="all")

    out.to_csv(cache_path)
    print(f"💾 已缓存: {cache_path}")
    print(f"📊 数据范围: {out.index.min().date()} → {out.index.max().date()} ({len(out)} 交易日)")

    return out


def _fetch_backtest_data_tickflow(
    tickers: List[str],
    years: int,
    cache_name: str,
    force_refresh: bool,
    include_ohlc: bool = False,
) -> pd.DataFrame:
    end_date = dt.date.today()
    cache_path = _build_cache_path(cache_name, years, TICKFLOW_PROVIDER, include_ohlc=include_ohlc)
    cached = _load_cached_frame(cache_path)

    if (
        not force_refresh
        and _has_required_columns(cached, tickers, include_ohlc=include_ohlc)
        and _cache_is_fresh(cached, end_date)
    ):
        print(f"✅ 使用缓存: {cache_path}")
        return cached

    try:
        client, client_mode = _build_tickflow_client()
    except RuntimeError:
        if cached is not None:
            print(f"⚠️ TickFlow 不可用，使用过期缓存: {cache_path}")
            return cached
        raise

    mode_label = "鉴权客户端" if client_mode == "authenticated" else "免费客户端"
    print(f"📥 使用 TickFlow {mode_label} 下载日线: {tickers} (最近 {years} 年) ...")

    count = min(max(years * 260 + 20, 260), 10_000)
    series_by_symbol = {}

    for symbol in tickers:
        try:
            frame = client.klines.get(symbol, period="1d", count=count, as_dataframe=True)
            series_by_symbol[symbol] = _normalize_tickflow_klines(
                frame, symbol, include_ohlc=include_ohlc
            )
        except Exception as exc:
            raise RuntimeError(f"TickFlow 下载 {symbol} 失败: {exc}") from exc

    if not series_by_symbol:
        raise RuntimeError("TickFlow 未返回任何日线数据")

    ordered_series = [series_by_symbol[symbol] for symbol in tickers if symbol in series_by_symbol]
    out = pd.concat(ordered_series, axis=1)
    out = _ensure_datetime_index(out)
    out = out.loc[out.index <= pd.Timestamp(end_date)]
    out["VIX"] = DEFAULT_FALLBACK_VIX
    out["RFR"] = DEFAULT_FALLBACK_RFR
    out = out.ffill().dropna(how="all")

    out.to_csv(cache_path)
    print(f"💾 已缓存: {cache_path}")
    print(f"📊 数据范围: {out.index.min().date()} → {out.index.max().date()} ({len(out)} 交易日)")

    return out


def _fetch_backtest_data_akshare(
    tickers: List[str],
    years: int,
    cache_name: str,
    force_refresh: bool,
    include_ohlc: bool = False,
) -> pd.DataFrame:
    end_date = dt.date.today()
    start_date = dt.date(end_date.year - years, end_date.month, min(end_date.day, 28))
    cache_path = _build_cache_path(cache_name, years, AKSHARE_PROVIDER, include_ohlc=include_ohlc)
    cached = _load_cached_frame(cache_path)

    if (
        not force_refresh
        and _has_required_columns(cached, tickers, include_ohlc=include_ohlc)
        and _cache_is_fresh(cached, end_date)
    ):
        print(f"✅ 使用缓存: {cache_path}")
        return cached

    try:
        ak = _import_akshare()
    except RuntimeError:
        if cached is not None:
            print(f"⚠️ AkShare 不可用，使用过期缓存: {cache_path}")
            return cached
        raise

    print(f"📥 使用 AkShare 下载指数日线: {tickers} ({start_date} → {end_date}) ...")

    series_by_symbol = {}
    for symbol in tickers:
        code = _symbol_code(symbol)
        try:
            frame = ak.index_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date.strftime("%Y%m%d"),
                end_date=end_date.strftime("%Y%m%d"),
            )
            if frame is None or frame.empty:
                frame = ak.stock_zh_index_daily(symbol=_akshare_index_symbol(symbol))
            series = _normalize_akshare_index_history(
                frame, symbol, include_ohlc=include_ohlc
            )
            series = series.loc[
                (series.index >= pd.Timestamp(start_date))
                & (series.index <= pd.Timestamp(end_date))
            ]
            series_by_symbol[symbol] = series
        except Exception as exc:
            raise RuntimeError(f"AkShare 下载 {symbol} 失败: {exc}") from exc

    if not series_by_symbol:
        raise RuntimeError("AkShare 未返回任何指数日线数据")

    ordered_series = [series_by_symbol[symbol] for symbol in tickers if symbol in series_by_symbol]
    out = pd.concat(ordered_series, axis=1)
    out = _ensure_datetime_index(out)
    out = out.loc[out.index <= pd.Timestamp(end_date)]
    out["VIX"] = DEFAULT_FALLBACK_VIX
    out["RFR"] = DEFAULT_FALLBACK_RFR
    out = out.ffill().dropna(how="all")

    out.to_csv(cache_path)
    print(f"💾 已缓存: {cache_path}")
    print(f"📊 数据范围: {out.index.min().date()} → {out.index.max().date()} ({len(out)} 交易日)")

    return out


def fetch_backtest_data(
    tickers: Optional[List[str]] = None,
    years: int = 10,
    cache_name: str = "bt_data",
    provider: str = AUTO_PROVIDER,
    force_refresh: bool = False,
    include_ohlc: bool = False,
) -> pd.DataFrame:
    """
    Fetch historical daily data for backtesting.

    Returns a DataFrame indexed by date with columns:
      - One column per underlying ticker (close / adjusted close prices)
      - Optional adjusted OHLC columns ('{ticker}__open', '__high', '__low') when include_ohlc=True
      - 'VIX' — volatility proxy for legacy option strategies
      - 'RFR' — annualized risk-free rate (real or fallback)

    Args:
        tickers: list of underlying tickers
        years: how many years of history to fetch
        cache_name: CSV cache file basename
        provider: auto | yfinance | tickflow | akshare
        force_refresh: skip cache and re-download
    """
    normalized_tickers = _normalize_tickers(tickers)
    resolved_provider = _resolve_data_provider(normalized_tickers, provider)

    if resolved_provider == AKSHARE_PROVIDER:
        return _fetch_backtest_data_akshare(
            tickers=normalized_tickers,
            years=years,
            cache_name=cache_name,
            force_refresh=force_refresh,
            include_ohlc=include_ohlc,
        )

    if resolved_provider == TICKFLOW_PROVIDER:
        return _fetch_backtest_data_tickflow(
            tickers=normalized_tickers,
            years=years,
            cache_name=cache_name,
            force_refresh=force_refresh,
            include_ohlc=include_ohlc,
        )

    return _fetch_backtest_data_yfinance(
        tickers=normalized_tickers,
        years=years,
        cache_name=cache_name,
        force_refresh=force_refresh,
        include_ohlc=include_ohlc,
    )
