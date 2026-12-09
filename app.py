import datetime as dt
import json
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtesting.canary import calculate_canary_timeline, calculate_switch_comparison
from backtesting.data import fetch_backtest_data
from config import (
    ETF_INFO,
    INDICATOR_INFO,
    L1_TICKERS,
    MACRO_TICKERS,
    PAGE_CONFIG,
    TARGET_ETFS,
    TIME_RANGES,
)
from db_manager import fetch_macro, fetch_market_daily
from notifications import send_feishu_alert
from services.market_state import calculate_market_state, get_state_config, get_all_state_configs
from utils import (
    analyze_smh_qqq_rs,
    calculate_divergence_metrics,
    get_fear_and_greed,
    get_stock_data,
    load_cached_stock_data,
    save_market_data_cache,
)
from premium_calculator import render_premium_dashboard
from services.option_scanner import OptionScanner

DEBUG_LOG_PATH = str(Path(__file__).parent / ".cursor" / "debug.log")


def _append_debug_log(payload: dict):
    """Append a small NDJSON log for debug mode; never crash the app."""
    try:
        Path(DEBUG_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        payload.setdefault("timestamp", int(dt.datetime.now().timestamp() * 1000))
        def _default(o):
            if hasattr(o, "item"): return o.item()
            if isinstance(o, (dt.date, dt.datetime)): return o.isoformat()
            return str(o)
        
        with open(DEBUG_LOG_PATH, "a") as _f:
            _f.write(json.dumps(payload, default=_default) + "\n")
    except Exception as e:
        # Swallow logging errors to avoid breaking the UI, but surface in terminal
        try:
            print(f"[debug-log-fail] {e}")
        except Exception:
            pass


def _debug_healthcheck(tag: str) -> bool:
    """
    Verify debug log path is writable; emit a log entry and return existence flag.
    Also prints a small caption in the sidebar for visibility.
    """
    _append_debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H0",
        "location": f"app.py:healthcheck:{tag}",
        "message": "healthcheck",
        "data": {"cwd": str(Path.cwd())},
    })
    exists = Path(DEBUG_LOG_PATH).exists()
    try:
        st.sidebar.caption(f"🛠 Debug log ready: {exists} @ {DEBUG_LOG_PATH}")
    except Exception:
        pass
    return exists


#region agent log
from ui.state import Keys as _Keys
if not st.session_state.get(_Keys.DEBUG_INIT_DONE):
    _append_debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H0",
        "location": "app.py:module:init",
        "message": "module loaded",
    })
    st.session_state[_Keys.DEBUG_INIT_DONE] = True
#endregion

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(**PAGE_CONFIG)

from ui.theme import inject_theme
inject_theme()


# -----------------------------------------------------------------------------
# Styled Components (Frontend Design)
# -----------------------------------------------------------------------------
def render_etf_stats(df: pd.DataFrame):
    if df is None or df.empty:
        return ""
    
    last = df.iloc[-1]
    prev = df.iloc[-2]
    
    # Calculate metrics
    price = last["Close"]
    change = price - prev["Close"]
    pct_change = (change / prev["Close"]) * 100
    rsi = last.get("RSI", 0)
    
    # Determine colors
    if change >= 0:
        change_color = "#059669" # Emerald
        change_bg = "#ecfdf5"    # Emerald-50
        sign = "+"
        arrow = "▲"
    else:
        change_color = "#e11d48" # Rose
        change_bg = "#fff1f2"    # Rose-50
        sign = ""
        arrow = "▼"
    
    # RSI Status
    rsi_status = "Neutral"
    rsi_color = "#64748b"
    if rsi > 70: 
        rsi_status = "Overbought"
        rsi_color = "#e11d48"
    elif rsi < 30: 
        rsi_status = "Oversold"
        rsi_color = "#059669"
    
    # Build HTML with single-line styles to avoid rendering issues
    container_style = "display:flex;gap:1.5rem;align-items:center;margin-bottom:0.5rem;background:#ffffff;padding:1rem 1.5rem;border-radius:12px;border:1px solid #f1f5f9;box-shadow:0 4px 6px -1px rgba(0,0,0,0.05);"
    label_style = "font-size:0.8rem;color:#64748b;font-weight:600;text-transform:uppercase;"
    price_style = "font-family:'Source Code Pro','SFMono-Regular',monospace;font-size:1.5rem;font-weight:600;color:#1f2937;"
    divider_style = "border-left:1px solid #f1f5f9;height:40px;"
    change_style = f"font-family:'Source Code Pro',monospace;font-size:1.1rem;font-weight:600;background-color:{change_bg};color:{change_color};padding:4px 12px;border-radius:8px;display:inline-block;margin-top:2px;"
    rsi_container_style = "display:flex;align-items:center;gap:8px;margin-top:2px;"
    rsi_value_style = "font-family:'Source Code Pro','SFMono-Regular',monospace;font-size:1.1rem;font-weight:600;color:#1f2937;"
    rsi_badge_style = f"font-size:0.75rem;background:{rsi_color}15;color:{rsi_color};padding:2px 8px;border-radius:12px;font-weight:600;"
    
    return f'<div style="{container_style}"><div><div style="{label_style}">Latest Price</div><div style="{price_style}">${price:.2f}</div></div><div style="{divider_style}"></div><div><div style="{label_style}">Daily Change</div><div style="{change_style}">{arrow} {sign}{change:.2f} ({sign}{pct_change:.2f}%)</div></div><div style="{divider_style}"></div><div><div style="{label_style}">RSI (14)</div><div style="{rsi_container_style}"><span style="{rsi_value_style}">{rsi:.1f}</span><span style="{rsi_badge_style}">{rsi_status}</span></div></div></div>'

def render_insight_card(title, content, type="warning"):
    colors = {
        "warning": {"bg": "#fffbeb", "border": "#f59e0b", "icon": "⚡️"},
        "info": {"bg": "#eff6ff", "border": "#3b82f6", "icon": "💡"},
        "danger": {"bg": "#fef2f2", "border": "#ef4444", "icon": "🚨"},
    }
    style = colors.get(type, colors["warning"])
    
    st.markdown(f"""
    <div style="
        background: {style['bg']}; 
        border-left: 4px solid {style['border']}; 
        padding: 1.5rem; 
        border-radius: 0 12px 12px 0; 
        margin: 1rem 0;
        font-family: 'Lato', sans-serif;">
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 0.5rem;">
            <span style="font-size: 1.2rem;">{style['icon']}</span>
            <span style="font-weight: 700; color: #1f2937; font-size: 1.1rem; font-family: 'Playfair Display', serif;">{title}</span>
        </div>
        <div style="color: #4b5563; font-size: 1rem; line-height: 1.6;">
            {content}
        </div>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Option Alpha Lab - 期权策略实验室
# -----------------------------------------------------------------------------
def render_option_alpha_lab(current_state: int = 0):
    """
    渲染期权策略实验室模块
    
    Args:
        current_state: 当前市场状态 (0=Attack, 1=Defense, 2=Escape)
    """
    st.sidebar.markdown("---")
    st.sidebar.header("🧪 Option Alpha Lab")
    
    # 状态感知提示
    state_hints = {
        0: ("🚀 建议策略: LEAPS Call", "进攻模式适合用深实值长期看涨期权替代 QLD", "#16a34a"),
        1: ("🛡️ 建议策略: 持有 QQQ", "防御模式，不建议额外期权操作", "#ea580c"),
        2: ("💰 建议策略: Sell Put (CSP)", "撤退模式适合卖 Put 收租等抄底", "#dc2626"),
    }
    
    hint_text, hint_desc, hint_color = state_hints.get(current_state, state_hints[0])
    
    st.sidebar.markdown(f"""
    <div style="background:linear-gradient(135deg, {hint_color}15, {hint_color}05); 
                padding:12px; border-radius:10px; border-left:3px solid {hint_color}; margin-bottom:12px;">
        <div style="font-weight:600; color:{hint_color}; font-size:0.95rem;">{hint_text}</div>
        <div style="font-size:0.8rem; color:#64748b; margin-top:4px;">{hint_desc}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # 标的选择
    ticker = st.sidebar.selectbox(
        "选择标的",
        ["QQQ", "SPY", "IWM"],
        index=0,
        key="option_scanner_ticker"
    )
    
    # 扫描按钮
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        scan_leaps = st.button("🚀 扫描 LEAPS", key="scan_leaps_btn", use_container_width=True)
    with col2:
        scan_csp = st.button("💰 扫描 CSP", key="scan_csp_btn", use_container_width=True)
    
    # 处理扫描请求
    if scan_leaps or scan_csp:
        try:
            scanner = OptionScanner(ticker=ticker)
            
            # API 状态检查
            if not scanner.is_available():
                st.sidebar.warning("⚠️ Polygon API 未配置，使用模拟数据演示")
            
            with st.sidebar:
                with st.spinner("正在扫描期权链..."):
                    if scan_leaps:
                        result = scanner.scan_leaps_call()
                        _render_leaps_result(result)
                    else:
                        result = scanner.scan_cash_secured_put()
                        _render_csp_result(result)
                        
        except Exception as e:
            st.sidebar.error(f"❌ 扫描失败: {str(e)}")
            st.sidebar.caption("请检查 POLYGON_API_KEY 配置")


def _render_leaps_result(result: dict):
    """渲染 LEAPS Call 扫描结果"""
    if result is None or result.get('error'):
        st.sidebar.error(result.get('message', '扫描失败') if result else '扫描失败')
        return
    
    # 警告提示
    if result.get('warning'):
        st.sidebar.warning(result['warning'])
    
    # Mock 数据提示
    if result.get('is_mock'):
        st.sidebar.caption("📊 模拟数据（请配置 API Key 获取实时数据）")
    
    # 合约卡片
    st.sidebar.markdown(f"""
    <div style="background:linear-gradient(135deg, #f0fdf4, #ecfdf5); 
                padding:16px; border-radius:12px; border:1px solid #bbf7d0; margin:8px 0;">
        <div style="font-size:0.75rem; color:#16a34a; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">
            🚀 LEAPS CALL
        </div>
        <div style="font-family:'Source Code Pro',monospace; font-size:1.1rem; font-weight:700; color:#1f2937; margin:8px 0;">
            {result.get('ticker', 'N/A')}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 关键指标
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("行权价", f"${result.get('strike', 0):.0f}")
        st.metric("Delta", f"{result.get('delta', 0):.2f}")
    with col2:
        st.metric("杠杆率", f"{result.get('leverage', 0):.1f}x")
        st.metric("溢价率", f"{result.get('premium_rate', 0):.1%}")
    
    st.sidebar.metric("剩余天数", f"{result.get('days_to_expiry', 0)} 天")
    st.sidebar.metric("期权价格", f"${result.get('last_price', 0):.2f}")
    
    # 操作建议
    recommendation = result.get('recommendation', '')
    if recommendation:
        st.sidebar.markdown(f"""
        <div style="background:#fffbeb; padding:12px; border-radius:8px; 
                    border-left:3px solid #f59e0b; margin-top:12px; font-size:0.85rem; color:#92400e;">
            {recommendation}
        </div>
        """, unsafe_allow_html=True)


def _render_csp_result(result: dict):
    """渲染 Cash-Secured Put 扫描结果"""
    if result is None or result.get('error'):
        st.sidebar.error(result.get('message', '扫描失败') if result else '扫描失败')
        return
    
    # 警告提示
    if result.get('warning'):
        st.sidebar.warning(result['warning'])
    
    # Mock 数据提示
    if result.get('is_mock'):
        st.sidebar.caption("📊 模拟数据（请配置 API Key 获取实时数据）")
    
    # 合约卡片
    st.sidebar.markdown(f"""
    <div style="background:linear-gradient(135deg, #fef2f2, #fff1f2); 
                padding:16px; border-radius:12px; border:1px solid #fecaca; margin:8px 0;">
        <div style="font-size:0.75rem; color:#dc2626; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">
            💰 CASH-SECURED PUT
        </div>
        <div style="font-family:'Source Code Pro',monospace; font-size:1.1rem; font-weight:700; color:#1f2937; margin:8px 0;">
            {result.get('ticker', 'N/A')}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 关键指标
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("行权价", f"${result.get('strike', 0):.0f}")
        st.metric("Delta", f"{result.get('delta', 0):.2f}")
    with col2:
        st.metric("权利金", f"${result.get('premium', 0):.0f}")
        st.metric("年化收益", f"{result.get('annualized_return', 0):.1%}")
    
    col3, col4 = st.sidebar.columns(2)
    with col3:
        st.metric("盈利概率", f"{result.get('prob_profit', 0):.0%}")
    with col4:
        st.metric("下跌缓冲", f"{result.get('downside_buffer', 0):.1%}")
    
    st.sidebar.metric("剩余天数", f"{result.get('days_to_expiry', 0)} 天")
    
    # 操作建议
    recommendation = result.get('recommendation', '')
    if recommendation:
        st.sidebar.markdown(f"""
        <div style="background:#eff6ff; padding:12px; border-radius:8px; 
                    border-left:3px solid #3b82f6; margin-top:12px; font-size:0.85rem; color:#1e40af;">
            {recommendation}
        </div>
        """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def analyze_signal(row):
    rsi = row.get("RSI")
    dist = row.get("Dist_MA200_Pct")
    if rsi is None or dist is None:
        return "数据不足"
    if dist < 0 and rsi < 35:
        return "🟢 极佳买点 (加倍)"
    if rsi < 30:
        return "🟢 超卖反弹 (买入)"
    if rsi > 75:
        return "🔴 严重超买 (警惕)"
    if dist > 0.20:
        return "🟠 估值过高 (持有)"
    return "⚪️ 正常定投"


def ensure_indicators(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty or "Close" not in df:
        return df
    if "SMA_20" not in df:
        df["SMA_20"] = df["Close"].rolling(20).mean()
    if "SMA_200" not in df:
        df["SMA_200"] = df["Close"].rolling(200).mean()
    if "RSI" not in df:
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
    if "Dist_MA200_Pct" not in df:
        df["Dist_MA200_Pct"] = (df["Close"] - df["SMA_200"]) / df["SMA_200"]
    return df


def _daterange_start(time_range: str) -> dt.date:
    today = dt.date.today()
    if time_range == "1y":
        return today - dt.timedelta(days=365)
    if time_range == "5y":
        return today - dt.timedelta(days=365 * 5)
    return today - dt.timedelta(days=365 * 2)


def _load_portfolio_tickers() -> tuple[List[str], bool]:
    store = None
    try:
        from portfolio_ledger.store import LedgerStore
        from portfolio_ledger.market_data import portfolio_tickers as _pl_tickers

        store = LedgerStore()
        tickers = [t for t in _pl_tickers(store) if not t.endswith((".SH", ".SZ"))]
        return tickers, False
    except Exception:
        return [], True
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()


@st.cache_data(ttl=120, show_spinner=False)
def _fetch_market_daily_cached(tickers_tuple: tuple[str, ...], start: str) -> pd.DataFrame:
    return fetch_market_daily(list(tickers_tuple), start=start)


def _load_local_market_snapshot(tickers_tuple: tuple[str, ...], period: str) -> Dict[str, pd.DataFrame]:
    cached = load_cached_stock_data(list(tickers_tuple), period)
    if not cached:
        return {}
    return {
        ticker: ensure_indicators(frame.copy())
        for ticker, frame in cached.items()
        if frame is not None and not frame.empty
    }


def _get_stock_data_force_refresh(tickers: List[str], period: str) -> Dict[str, pd.DataFrame]:
    try:
        return get_stock_data(tickers, period=period, force_refresh=True)
    except TypeError as exc:
        if "force_refresh" not in str(exc):
            raise
        return get_stock_data(tickers, period=period)


def _stock_from_market_daily(market_df: Optional[pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    if market_df is None or market_df.empty:
        return {}
    market_df = market_df.copy()
    market_df["date"] = pd.to_datetime(market_df["date"])
    stock_data: Dict[str, pd.DataFrame] = {}
    for ticker in market_df["ticker"].unique():
        sub = market_df[market_df["ticker"] == ticker].sort_values("date")
        df = pd.DataFrame(index=sub["date"].values)
        df["Close"] = sub["close"].values
        if "open" in sub.columns:
            df["Open"] = sub["open"].values
        if "high" in sub.columns:
            df["High"] = sub["high"].values
        if "low" in sub.columns:
            df["Low"] = sub["low"].values
        if "volume" in sub.columns:
            df["Volume"] = sub["volume"].values
        if "rsi_14" in sub.columns:
            df["RSI"] = sub["rsi_14"].values
        if "ma200_dist_pct" in sub.columns:
            df["Dist_MA200_Pct"] = sub["ma200_dist_pct"].values
        stock_data[ticker] = ensure_indicators(df.dropna(subset=["Close"]))
    return stock_data


def load_market_data(time_range: str, refresh: bool = False):
    start_date = _daterange_start(time_range)
    portfolio_tickers, portfolio_ticker_error = _load_portfolio_tickers()
    tickers = sorted(set(TARGET_ETFS + MACRO_TICKERS + L1_TICKERS + portfolio_tickers))
    tickers_tuple = tuple(tickers)

    stock_data = _load_local_market_snapshot(tickers_tuple, time_range)
    pivot_close = build_pivot_from_stock(stock_data, tickers)
    source = "LOCAL SNAPSHOT"

    #region agent log
    _append_debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H1",
        "location": "app.py:load_market_data:start",
        "message": "load_market_data start",
        "data": {
            "time_range": time_range,
            "refresh": refresh,
            "start_date": start_date.isoformat(),
            "ticker_count": len(tickers),
            "local_ticker_count": len(stock_data),
        },
    })
    #endregion

    if not refresh:
        if portfolio_ticker_error:
            st.warning("持仓标的列表读取失败，本次先加载固定观察列表；刷新时会自动重试。")
        missing_after_load = [t for t in tickers if t not in stock_data or stock_data[t] is None or stock_data[t].empty]
        _append_debug_log({
            "sessionId": "debug-session",
            "runId": "pre-fix",
            "hypothesisId": "H2",
            "location": "app.py:load_market_data:end",
            "message": "load_market_data end",
            "data": {
                "source": source,
                "stock_data_keys": list(stock_data.keys()),
                "missing_tickers": missing_after_load,
                "pivot_close_present": pivot_close is not None,
            },
        })
        return stock_data, pivot_close, source

    old_stock_data = {ticker: frame.copy() for ticker, frame in stock_data.items()}
    old_pivot_close = pivot_close

    try:
        market_df = _fetch_market_daily_cached(tickers_tuple, start_date.isoformat())
        db_data = _stock_from_market_daily(market_df)
        stock_data.update(db_data)

        #region agent log
        _append_debug_log({
            "sessionId": "debug-session",
            "runId": "pre-fix",
            "hypothesisId": "H1",
            "location": "app.py:load_market_data:post_db",
            "message": "after db fetch",
            "data": {
                "market_rows": len(market_df) if market_df is not None else 0,
                "db_ticker_count": len(db_data),
            },
        })
        #endregion

        today = dt.date.today()
        stale_tickers = []
        for ticker, frame in stock_data.items():
            latest_value = pd.to_datetime(frame.index, errors="coerce").max()
            if pd.isna(latest_value) or (today - latest_value.date()).days > 2:
                stale_tickers.append(ticker)

        missing_tickers = [ticker for ticker in tickers if ticker not in stock_data]
        api_tickers = [ticker for ticker in tickers if ticker in missing_tickers or ticker in stale_tickers]
        api_data = _get_stock_data_force_refresh(api_tickers, time_range) if api_tickers else {}
        api_success_tickers = []
        for ticker in api_tickers:
            api_df = api_data.get(ticker)
            if api_df is None or api_df.empty:
                continue
            stock_data[ticker] = ensure_indicators(api_df.copy())
            api_success_tickers.append(ticker)

        for ticker, frame in stock_data.items():
            if frame is not None and not frame.empty:
                save_market_data_cache(ticker, time_range, frame)

        stale_fallback_tickers = [
            ticker for ticker in stale_tickers if ticker not in api_success_tickers
        ]
        pivot_close = build_pivot_from_stock(stock_data, tickers)
        source_parts = []
        if stock_data:
            source_parts.append("LOCAL")
        if db_data:
            source_parts.append("DB")
        if api_success_tickers:
            source_parts.append("API")
        source = " + ".join(dict.fromkeys(source_parts)) or "LOCAL SNAPSHOT"
        if stale_fallback_tickers:
            source += "（含旧数据）"

        if portfolio_ticker_error:
            st.warning("持仓标的列表读取失败，本次先加载固定观察列表；刷新时会自动重试。")
        if stale_fallback_tickers:
            st.warning(
                "以下标的实时补抓失败，暂时保留本地旧数据："
                + ", ".join(stale_fallback_tickers)
            )
    except Exception as exc:
        stock_data = old_stock_data
        pivot_close = old_pivot_close
        source = "LOCAL SNAPSHOT（刷新失败）"
        st.warning(f"刷新失败，已保留本地旧快照：{type(exc).__name__}")

    missing_after_load = [t for t in tickers if t not in stock_data or stock_data[t] is None or stock_data[t].empty]
    #region agent log
    _append_debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H2",
        "location": "app.py:load_market_data:end",
        "message": "load_market_data end",
        "data": {
            "source": source,
            "stock_data_keys": list(stock_data.keys()),
            "missing_tickers": missing_after_load,
            "pivot_close_present": pivot_close is not None
        },
    })
    #endregion

    return stock_data, pivot_close, source


def build_pivot_from_stock(stock_data: dict, tickers: List[str]) -> Optional[pd.DataFrame]:
    frames = {}
    for t in tickers:
        df = stock_data.get(t)
        if df is not None and "Close" in df:
            frames[t] = df["Close"]
    if not frames:
        return None
    return pd.concat(frames, axis=1)


@st.cache_data(ttl=3600)
def load_canary_research(years: int = 20):
    try:
        data = fetch_backtest_data(
            tickers=["QQQ", "SOXX"],
            years=years,
            cache_name=f"app_canary_switch_{years}y",
            provider="yfinance",
        )
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), str(exc)

    qqq = pd.DataFrame({"Close": data["QQQ"]}).dropna()
    soxx = pd.DataFrame({"Close": data["SOXX"]}).dropna()
    signals, summary = calculate_switch_comparison(qqq, soxx)
    return signals, summary, None


@st.cache_data(ttl=1800, show_spinner=False)
def load_macro():
    macro_df = fetch_macro()
    if macro_df is None or macro_df.empty:
        return None
    macro_df["date"] = pd.to_datetime(macro_df["date"])
    return macro_df.sort_values("date")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
# Custom Plotly theme - Soft Editorial (light)
ALPHAPILOT_PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Lato, sans-serif", "color": "#64748b"},
        "title": {"font": {"family": "Playfair Display, serif", "color": "#1f2937", "size": 20}},
        "xaxis": {
            "gridcolor": "#f1f5f9",
            "linecolor": "#f1f5f9",
            "tickfont": {"color": "#64748b"},
        },
        "yaxis": {
            "gridcolor": "#f1f5f9",
            "linecolor": "#f1f5f9",
            "tickfont": {"color": "#64748b"},
        },
        "colorway": ["#ea580c", "#059669", "#3b82f6", "#8b5cf6", "#e11d48", "#f59e0b"],
    }
}


def main():
    # Inject grain texture
    st.markdown('<div class="app-texture"></div>', unsafe_allow_html=True)

    st.markdown(
        '''
        <div class="ap-header">
            <div class="ap-header-badge">LIVE · MARKET INTELLIGENCE</div>
            <div class="ap-header-title">AlphaPilot</div>
            <div class="ap-header-sub">The Engineer&apos;s Market Intelligence Terminal</div>
            <div class="ap-header-rule"></div>
        </div>
        ''',
        unsafe_allow_html=True
    )

    workspace_options = ["TODAY", "TECHNICAL", "MACRO", "ARBITRAGE", "BACKTEST", "DIVLOWVOL", "PORTFOLIO"]
    if "main_workspace" not in st.session_state:
        st.session_state["main_workspace"] = "TODAY"
    active_workspace = st.segmented_control(
        "Workspace",
        workspace_options,
        key="main_workspace",
        label_visibility="collapsed",
        width="stretch",
    ) or "TODAY"

    if active_workspace == "TODAY":
        from personal_advisor.streamlit_view import render_today
        render_today()
        return

    # Debug healthcheck ensures log file is created early
    _debug_healthcheck("main_entry")

    # Sidebar
    st.sidebar.header("⚙️ 驾驶舱设置")
    time_range = st.sidebar.radio("时间范围", TIME_RANGES, index=1)
    refresh_requested = st.sidebar.button("🔄 刷新数据")

    with st.spinner("正在读取数据..."):
        stock_data, pivot_close, source = load_market_data(time_range, refresh=refresh_requested)
        macro_df = load_macro() if refresh_requested else None
        rs_df, rs_signal = analyze_smh_qqq_rs(stock_data)

    st.sidebar.caption(f"📊 数据源: {source.upper()}")

    if not stock_data:
        if refresh_requested:
            st.error("刷新未获得可用行情，且当前没有本地快照，请稍后重试。")
        else:
            st.info("暂无本地行情快照，请点击左侧“刷新数据”。首次刷新完成后，再次打开将直接读取本地数据。")
        return

    # -------------------------------------------------------------------------
    # 计算当前市场状态 (用于 Option Alpha Lab)
    # -------------------------------------------------------------------------
    current_market_state = calculate_market_state(stock_data, pivot_close)
    
    # 渲染 Option Alpha Lab (侧边栏)
    render_option_alpha_lab(current_market_state)

    # Macro Dashboard
    st.subheader("📡 宏观天眼 (Macro Environment)")
    col1, col2, col3 = st.columns(3)

    # 1) CNN Fear & Greed
    with col1:
        fng_score, fng_label = (None, None)
        if macro_df is not None and not macro_df.empty and macro_df["fear_greed_index"].notna().any():
            valid = macro_df[macro_df["fear_greed_index"].notna()]
            if not valid.empty:
                fng_score = valid.iloc[-1]["fear_greed_index"]
                fng_label = "DB"
        if fng_score is None and refresh_requested:
            fng_score, fng_label = get_fear_and_greed()
        if fng_score is not None:
            delta_color = "off"
            status = fng_label
            if fng_score < 25:
                status = "极度恐惧 (买!)"; delta_color = "inverse"
            elif fng_score > 75:
                status = "极度贪婪 (警惕!)"; delta_color = "normal"
            st.metric("CNN 恐慌贪婪指数", f"{fng_score:.0f}", status, delta_color=delta_color)
        else:
            st.metric("CNN 恐慌贪婪指数", "待更新", "")

    # 2) VIX
    with col2:
        vix_val = None; vix_series = None
        if macro_df is not None and not macro_df.empty and macro_df["vix_close"].notna().any():
            valid = macro_df[macro_df["vix_close"].notna()]
            if not valid.empty:
                vix_val = float(valid.iloc[-1]["vix_close"])
                vix_series = valid.set_index("date")["vix_close"]
        elif stock_data.get("^VIX") is not None:
            vix_df = stock_data["^VIX"]
            if not vix_df.empty:
                vix_val = vix_df.iloc[-1]["Close"]
                vix_series = vix_df["Close"]
        elif refresh_requested:
            api_vix = _get_stock_data_force_refresh(["^VIX"], period="6mo")
            if api_vix.get("^VIX") is not None:
                vix_df = api_vix["^VIX"]
                vix_val = vix_df.iloc[-1]["Close"]
                vix_series = vix_df["Close"]

        if vix_val is not None and not pd.isna(vix_val):
            delta_vix = 0
            if vix_series is not None and len(vix_series) > 1:
                delta_vix = vix_val - vix_series.iloc[-2]
            st.metric("VIX 恐慌指数", f"{vix_val:.2f}", f"{delta_vix:.2f}", delta_color="inverse")
            with st.expander("📉 VIX 趋势", expanded=False):
                if vix_series is not None:
                    st.line_chart(vix_series.tail(90), height=150)
        else:
            st.metric("VIX 恐慌指数", "待更新", "")

    # 3) TNX
    with col3:
        tnx_val = None; tnx_series = None
        if macro_df is not None and not macro_df.empty and macro_df["us10y_yield"].notna().any():
            valid = macro_df[macro_df["us10y_yield"].notna()]
            if not valid.empty:
                tnx_val = float(valid.iloc[-1]["us10y_yield"])
                tnx_series = valid.set_index("date")["us10y_yield"]
        elif stock_data.get("^TNX") is not None:
            tnx_df = stock_data["^TNX"]
            if not tnx_df.empty:
                tnx_val = tnx_df.iloc[-1]["Close"]
                tnx_series = tnx_df["Close"]
        elif refresh_requested:
            api_tnx = _get_stock_data_force_refresh(["^TNX"], period="6mo")
            if api_tnx.get("^TNX") is not None:
                tnx_df = api_tnx["^TNX"]
                tnx_val = tnx_df.iloc[-1]["Close"]
                tnx_series = tnx_df["Close"]

        if tnx_val is not None and not pd.isna(tnx_val):
            delta_tnx = 0
            if tnx_series is not None and len(tnx_series) > 1:
                delta_tnx = tnx_val - tnx_series.iloc[-2]
            st.metric("美债 10年期收益率", f"{tnx_val:.2f}%", f"{delta_tnx:.2f}", delta_color="inverse")
            with st.expander("📈 收益率趋势", expanded=False):
                if tnx_series is not None:
                    st.line_chart(tnx_series.tail(90), height=150)
        else:
            st.metric("美债 10年期收益率", "待更新", "")

    st.divider()

    # Asset Overview
    st.subheader("🏥 核心资产体检表 (Asset Overview)")
    summary_data = []
    for t in TARGET_ETFS:
        df = stock_data.get(t)
        if df is not None and not df.empty:
            latest = df.iloc[-1]
            summary_data.append({
                "标的": t,
                "现价": f"${latest['Close']:.2f}",
                "RSI (14)": round(latest.get("RSI", float("nan")), 1) if "RSI" in latest else None,
                "年线乖离率": f"{latest.get('Dist_MA200_Pct', float('nan')):.1%}" if "Dist_MA200_Pct" in latest else "N/A",
                "信号": analyze_signal(latest)
            })
    summary_df = pd.DataFrame(summary_data)

    missing_targets = [t for t in TARGET_ETFS if t not in stock_data or stock_data[t] is None or stock_data[t].empty]
    #region agent log
    _append_debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H3",
        "location": "app.py:main:asset_overview",
        "message": "asset overview summary",
        "data": {
            "summary_rows": len(summary_df),
            "missing_targets": missing_targets
        },
    })
    #endregion

    def highlight_rsi(val):
        if pd.isna(val): return ''
        if val < 30: return 'background-color: rgba(0,255,0,0.2); color: green'
        if val > 70: return 'background-color: rgba(255,0,0,0.2); color: red'
        return ''
    styler = summary_df.style
    if "RSI (14)" in summary_df.columns:
        styler = styler.map(highlight_rsi, subset=["RSI (14)"])
    st.dataframe(styler, width="stretch", hide_index=True)


    st.divider()

    # Render only the selected workspace. st.tabs executes every tab on each rerun,
    # which makes a normal page open pay for macro, backtest, and portfolio work.
    if active_workspace == "TECHNICAL":
        st.subheader("📊 所有标的技术分析")
        st.caption("点击展开查看各标的详细技术图表")
        
        # Display all ETFs in expandable sections
        # Modern Pill Navigation
        st.write("") # Spacer
        
        # 1. Selector Row
        selected_ticker = st.radio(
            "Select Asset", 
            TARGET_ETFS, 
            horizontal=True, 
            label_visibility="collapsed",
            key="etf_selector_main"
        )
        
        # 2. Display Area
        etf_ticker = selected_ticker
        etf_df = stock_data.get(etf_ticker)
        
        # Fallback fetch if needed
        if refresh_requested and (etf_df is None or not all(c in etf_df.columns for c in ["Open","High","Low","Close"])):
            api_detail = _get_stock_data_force_refresh([etf_ticker], period=time_range)
            etf_df = api_detail.get(etf_ticker)
            
        # 3. Content Card with Animation
        if etf_df is not None and not etf_df.empty:
            st.markdown(f"""
            <div style="animation: fadeInUp 0.5s ease-out;">
                <h3 style="margin-top:0; color: #ea580c; display:flex; align-items:center;">
                    📈 {etf_ticker} <span style="font-size:0.8em; color:#64748b; margin-left:10px; font-weight:400;">{ETF_INFO.get(etf_ticker, {}).get('name', '')}</span>
                </h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Info Section
            if etf_ticker in ETF_INFO:
                info = ETF_INFO[etf_ticker]
                # Convert markdown bold (**text**) to HTML <strong> tags
                import re
                desc_html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', info['desc'])
                st.markdown(f"""
                <div style="background:var(--ap-bg-card); padding:1rem; border-radius:12px; border:1px solid var(--ap-border); margin-bottom:1.5rem;">
                    <div style="font-style:italic; margin-bottom:0.5rem;">{desc_html}</div>
                    <div style="display:flex; gap:10px; font-size:0.9rem;">
                        <span style="background:#ecfdf5; color:#059669; padding:2px 8px; border-radius:6px; font-weight:600;">🎯 {info['strategy']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Quick Stats Banner
            st.markdown(render_etf_stats(etf_df), unsafe_allow_html=True)

            # Chart
            fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                                row_heights=[0.5,0.15,0.15,0.1],
                                subplot_titles=("Price & MAs","RSI","MACD","Volume"))
            fig.add_trace(go.Candlestick(x=etf_df.index, open=etf_df["Open"], high=etf_df["High"],
                                            low=etf_df["Low"], close=etf_df["Close"], name="Price"), row=1,col=1)
            fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["SMA_20"], name="MA20", line=dict(color="#f59e0b")), row=1,col=1)
            fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["SMA_200"], name="MA200", line=dict(color="#3b82f6")), row=1,col=1)
            if "BB_Upper" in etf_df and "BB_Lower" in etf_df:
                fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["BB_Upper"], showlegend=False, line=dict(color="#94a3b8", dash="dot", width=0)), row=1,col=1)
                fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["BB_Lower"], showlegend=False, line=dict(color="#94a3b8", dash="dot", width=0),
                                            fill="tonexty", fillcolor="rgba(148, 163, 184, 0.1)"), row=1,col=1)
            fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["RSI"], name="RSI", line=dict(color="#8b5cf6")), row=2,col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="#e11d48", row=2,col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="#10b981", row=2,col=1)
            if "MACD_Hist" in etf_df.columns:
                fig.add_trace(go.Bar(x=etf_df.index, y=etf_df["MACD_Hist"], name="MACD Hist",
                                        marker_color=["#10b981" if v>=0 else "#e11d48" for v in etf_df["MACD_Hist"]]), row=3,col=1)
            if "MACD" in etf_df.columns:
                fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["MACD"], name="MACD", line=dict(color="#3b82f6")), row=3,col=1)
            if "MACD_Signal" in etf_df.columns:
                fig.add_trace(go.Scatter(x=etf_df.index, y=etf_df["MACD_Signal"], name="Signal", line=dict(color="#f59e0b")), row=3,col=1)
            if "Volume" in etf_df.columns:
                colors = ["#e11d48" if r.Open - r.Close >=0 else "#10b981" for _, r in etf_df.iterrows()]
                fig.add_trace(go.Bar(x=etf_df.index, y=etf_df["Volume"], name="Volume", marker_color=colors), row=4,col=1)
            
            # Apply custom theme
            fig.update_layout(
                height=700,
                template="plotly_white",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Lato, sans-serif", color="#64748b"),
                xaxis_rangeslider_visible=False,
                legend=dict(orientation="h", y=1.02),
                margin=dict(l=10, r=10, t=30, b=10),
            )
            fig.update_xaxes(gridcolor="#f1f5f9", linecolor="#f1f5f9")
            fig.update_yaxes(gridcolor="#f1f5f9", linecolor="#f1f5f9")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"⚠️ {etf_ticker} 数据不可用")
        
        # Indicator explanation at the bottom (Collapsible manual)
        with st.expander("📚 指标解读手册"):
            st.markdown("""
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem;">
            """, unsafe_allow_html=True)
            for k,v in INDICATOR_INFO.items():
                st.markdown(f"<div><strong style='color:#ea580c'>{k}</strong><br><span style='font-size:0.9em; color:#64748b'>{v}</span></div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # Macro / L1
    if active_workspace == "MACRO":
        if pivot_close is None:
            pivot_close = build_pivot_from_stock(stock_data, L1_TICKERS)
        if pivot_close is not None:
            pivot_close = pivot_close.sort_index()

            # AI 产业链背离
            if "QQQ" in pivot_close and "SOXX" in pivot_close:
                st.subheader("QQQ Price vs SOXX Drawdown")
                qqq_df = stock_data.get("QQQ")
                soxx_df = stock_data.get("SOXX")

                div_df = None
                if qqq_df is not None and soxx_df is not None and (not qqq_df.empty) and (not soxx_df.empty):
                    div_df = calculate_divergence_metrics(qqq_df, soxx_df, window=60)

                # Fallback to ratio series if divergence metrics unavailable
                qqq_series = pivot_close["QQQ"].dropna()
                soxx_dd_series = None
                if div_df is not None and (not div_df.empty) and "SOXX_DD" in div_df.columns:
                    soxx_dd_series = div_df["SOXX_DD"].dropna()
                fig1 = make_subplots(specs=[[{"secondary_y": True}]])
                fig1.add_trace(go.Scatter(x=qqq_series.index, y=qqq_series, name="QQQ Price", line=dict(color="#3b82f6", width=2)), secondary_y=False)
                if soxx_dd_series is not None and len(soxx_dd_series) > 0:
                    fig1.add_trace(
                        go.Scatter(
                            x=soxx_dd_series.index,
                            y=soxx_dd_series,
                            name="SOXX Drawdown (60D)",
                            fill="tozeroy",
                            line=dict(color="#ea580c"),
                            opacity=0.15,
                        ),
                        secondary_y=True,
                    )
                    # 警戒线：-7% 严重背离阈值
                    fig1.add_hline(
                        y=-0.07,
                        line_dash="dash",
                        line_color="#e11d48",
                        line_width=1.5,
                        annotation_text="⚠️ -7% 警戒线",
                        annotation_position="bottom right",
                        annotation_font_color="#e11d48",
                        secondary_y=True,
                    )
                else:
                    ratio_series = (pivot_close["SOXX"] / pivot_close["QQQ"]).dropna()
                    fig1.add_trace(
                        go.Scatter(
                            x=ratio_series.index,
                            y=ratio_series,
                            name="SOXX/QQQ",
                            fill="tozeroy",
                            line=dict(color="#ea580c"),
                            opacity=0.1,
                        ),
                        secondary_y=True,
                    )
                fig1.update_layout(
                    template="plotly_white", 
                    height=400, 
                    title="QQQ Price vs SOXX Drawdown (60D Rolling Max)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Lato, sans-serif", color="#64748b"),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="left",
                        x=0
                    ),
                    margin=dict(r=80),
                )
                fig1.update_xaxes(gridcolor="#f1f5f9")
                fig1.update_yaxes(gridcolor="#f1f5f9", secondary_y=False)
                # 右侧 Y 轴格式化为百分比
                fig1.update_yaxes(
                    gridcolor="#f1f5f9",
                    tickformat=".0%",
                    title_text="SOXX Drawdown",
                    secondary_y=True,
                )
                st.plotly_chart(fig1, use_container_width=True)
                if div_df is not None and (not div_df.empty):
                    latest = div_df.iloc[-1]
                    signal = latest.get("Divergence_Signal", "🟢 趋势健康")
                    qqq_dd = latest.get("QQQ_DD")
                    soxx_dd = latest.get("SOXX_DD")

                    # Compact summary
                    dd_text = ""
                    try:
                        if pd.notna(qqq_dd) and pd.notna(soxx_dd):
                            dd_text = f"QQQ DD: {qqq_dd:.1%} | SOXX DD: {soxx_dd:.1%}"
                    except Exception:
                        dd_text = ""

                    render_insight_card(
                        "背离信号 (60日回撤)",
                        f"{signal}  {dd_text}",
                        "warning" if "🔴" in str(signal) else ("info" if "🟠" in str(signal) else "info"),
                    )

                    # 状态集建议开关
                    show_state_advice = st.toggle("📊 显示状态集建议", value=False, key="state_advice_toggle")
                    if show_state_advice:
                        # 通知设置（飞书）
                        enable_feishu = st.toggle(
                            "🔔 Stage 切换时通知飞书机器人",
                            value=False,
                            key="enable_feishu_stage_alert",
                            help="当阶段发生切换时发送飞书消息；同一交易日内同一跃迁只提醒一次（需配置 FEISHU_WEBHOOK 环境变量）。",
                        )

                        # 计算 SOXX/QQQ Ratio 趋势
                        ratio_series = (pivot_close["SOXX"] / pivot_close["QQQ"]).dropna()
                        ratio_trend_up = False
                        if len(ratio_series) >= 20:
                            ratio_sma20 = ratio_series.rolling(20).mean()
                            if len(ratio_sma20) >= 2 and ratio_sma20.iloc[-1] > ratio_sma20.iloc[-5]:
                                ratio_trend_up = True

                        # 风险补充：TLT 与 QQQ 正相关且 TLT 暴跌（股债双杀风险）
                        bonds_crash_risk = False
                        try:
                            if "TLT" in pivot_close and "QQQ" in pivot_close:
                                df_corr = pivot_close[["TLT", "QQQ"]].dropna().tail(60)
                                if len(df_corr) >= 20:
                                    corr_tlt_qqq = df_corr["TLT"].pct_change().corr(df_corr["QQQ"].pct_change())
                                    tlt_dd_20 = df_corr["TLT"].iloc[-1] / df_corr["TLT"].rolling(20, min_periods=5).max().iloc[-1] - 1
                                    if pd.notna(corr_tlt_qqq) and pd.notna(tlt_dd_20):
                                        bonds_crash_risk = (corr_tlt_qqq > 0) and (tlt_dd_20 < -0.05)
                        except Exception:
                            bonds_crash_risk = False

                        # 确定当前状态
                        if ("🔴" in str(signal)) or bonds_crash_risk:
                            current_state = 2  # Escape Mode
                        elif "🟠" in str(signal):
                            current_state = 1  # Defense Mode
                        else:
                            current_state = 0  # Attack Mode (绿色 或 Ratio 上涨)

                        state_configs = {
                            0: {
                                "name": "⚔️ State 0: 进攻模式 (Attack Mode)",
                                "signal": "SOXX/QQQ Ratio 趋势向上 或 Divergence 为绿色",
                                "position": "100% QLD（或 50% QLD + 50% QQQ）",
                                "logic": "硬件基建疯狂，应用端跟进，牛市主升浪。<strong>这时候要贪婪。</strong>",
                                "color": "#16a34a",
                                "bg": "#f0fdf4",
                            },
                            1: {
                                "name": "🛡️ State 1: 防御模式 (Defense Mode)",
                                "signal": "Divergence 亮起 🟠 橙色预警（QQQ 新高，但 SOXX 滞涨）",
                                "position": "卖出所有 QLD，换成 QQQ（1倍杠杆）",
                                "logic": "动能减弱，再拿 2倍杠杆风险收益比（Sharpe Ratio）变差。降回 1倍，既不踏空，又规避了杠杆损耗。",
                                "color": "#ea580c",
                                "bg": "#fff7ed",
                            },
                            2: {
                                "name": "🚨 State 2: 撤退模式 (Escape Mode)",
                                "signal": "Divergence 亮起 🔴 红色警报（严重背离）或 TLT 与 QQQ 正相关且 TLT 暴跌",
                                "position": "卖出 QQQ，换成 SGOV / 现金",
                                "logic": "市场即将反转，<strong>保住胜利果实。</strong>",
                                "color": "#dc2626",
                                "bg": "#fef2f2",
                            },
                        }

                        # 任意状态切换时通知（按交易日去重，避免刷屏）
                        from ui.state import Keys
                        prev_state = st.session_state.get(Keys.MS_PREV_STATE)
                        if prev_state is None:
                            st.session_state[Keys.MS_PREV_STATE] = current_state
                        else:
                            if enable_feishu and current_state != prev_state:
                                # 交易日：尽量使用 div_df 的最新日期（更贴近数据），否则用本地日期兜底
                                trade_day = None
                                try:
                                    if div_df is not None and (not div_df.empty):
                                        trade_day = pd.to_datetime(div_df.index[-1]).date().isoformat()
                                except Exception:
                                    trade_day = None
                                if not trade_day:
                                    trade_day = dt.date.today().isoformat()

                                dedup_key = f"{trade_day}:{prev_state}->{current_state}"
                                sent_keys = st.session_state.get(Keys.MS_FEISHU_SENT, set())

                                # session_state 里可能已有非 set 的脏值，做一次保护
                                if not isinstance(sent_keys, set):
                                    sent_keys = set()

                                if dedup_key in sent_keys:
                                    # 已经在本交易日发过同向提醒，跳过推送但继续渲染剩余 tab
                                    st.session_state[Keys.MS_PREV_STATE] = current_state
                                else:
                                    title = f"AI 状态机切换：Stage {prev_state} → Stage {current_state}"
                                    details = [
                                        f"Divergence: {signal}",
                                    ]
                                    try:
                                        if pd.notna(qqq_dd) and pd.notna(soxx_dd):
                                            details.append(f"QQQ DD: {qqq_dd:.1%} | SOXX DD: {soxx_dd:.1%}")
                                    except Exception:
                                        pass
                                    if bonds_crash_risk:
                                        details.append("风险因子：TLT 与 QQQ 正相关 + TLT 暴跌")
                                    ok = send_feishu_alert(title, "\n".join(details))
                                    if ok:
                                        sent_keys.add(dedup_key)
                                        st.session_state[Keys.MS_FEISHU_SENT] = sent_keys

                            st.session_state[Keys.MS_PREV_STATE] = current_state

                        cfg = state_configs[current_state]
                        st.markdown(
                            f"""
                            <div style="background:{cfg['bg']}; border-left:4px solid {cfg['color']}; padding:16px 20px; border-radius:8px; margin:12px 0;">
                                <div style="font-size:1.1rem; font-weight:700; color:{cfg['color']}; margin-bottom:8px;">{cfg['name']}</div>
                                <div style="font-size:0.9rem; color:#475569; margin-bottom:6px;"><strong>信号：</strong>{cfg['signal']}</div>
                                <div style="font-size:0.9rem; color:#475569; margin-bottom:6px;"><strong>持仓建议：</strong>{cfg['position']}</div>
                                <div style="font-size:0.9rem; color:#64748b;"><strong>逻辑：</strong>{cfg['logic']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        # 显示所有状态概览（折叠）
                        with st.expander("📖 查看完整状态集说明"):
                            for state_id, state_cfg in state_configs.items():
                                is_current = state_id == current_state
                                border_style = f"border:2px solid {state_cfg['color']};" if is_current else "border:1px solid #f1f5f9;"
                                st.markdown(
                                    f"""
                                    <div style="background:{state_cfg['bg']}; {border_style} padding:12px 16px; border-radius:6px; margin:8px 0;">
                                        <div style="font-size:1rem; font-weight:600; color:{state_cfg['color']};">{state_cfg['name']} {'← 当前' if is_current else ''}</div>
                                        <div style="font-size:0.85rem; color:#475569; margin-top:4px;"><strong>信号：</strong>{state_cfg['signal']}</div>
                                        <div style="font-size:0.85rem; color:#475569;"><strong>持仓：</strong>{state_cfg['position']}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                else:
                    # Keep legacy heuristic if metrics unavailable
                    ratio_series = (pivot_close["SOXX"] / pivot_close["QQQ"]).dropna()
                    if len(qqq_series) > 20 and len(ratio_series) > 20 and qqq_series.iloc[-1] > qqq_series.iloc[-20:].max() and ratio_series.iloc[-1] < ratio_series.iloc[-20:].max():
                        render_insight_card(
                            "硬件动能衰竭预警",
                            "QQQ 创出新高的同时，芯片股相对于 QQQ 的强度 (SOXX/QQQ) 却在走低。这通常意味着市场由少数权重股拉动，由于芯片是本轮 AI 硬件周期的核心，这种背离值得警惕。",
                            "warning",
                        )

                if qqq_df is not None and soxx_df is not None and (not qqq_df.empty) and (not soxx_df.empty):
                    st.subheader("5% Canary · QQQ + SOXX")
                    st.caption("保留 QQQ 的 MA200 结构过滤，只比较 QQQ / SOXX 的风险切换触发器：现有 60 日回撤阈值 vs 5% Canary 速度信号。")

                    qqq_canary = calculate_canary_timeline(qqq_df["Close"])
                    soxx_canary = calculate_canary_timeline(soxx_df["Close"])
                    recent_signals, _ = calculate_switch_comparison(qqq_df, soxx_df)

                    common_index = qqq_canary.index.intersection(soxx_canary.index)
                    if not recent_signals.empty:
                        common_index = common_index.intersection(recent_signals.index)

                    if len(common_index) >= 60:
                        qqq_plot = qqq_canary.loc[common_index]
                        soxx_plot = soxx_canary.loc[common_index]
                        signal_plot = recent_signals.loc[common_index] if not recent_signals.empty else pd.DataFrame(index=common_index)

                        fig_canary = make_subplots(
                            rows=2,
                            cols=1,
                            shared_xaxes=True,
                            vertical_spacing=0.08,
                            row_heights=[0.62, 0.38],
                        )
                        fig_canary.add_trace(
                            go.Scatter(
                                x=qqq_plot.index,
                                y=qqq_plot["Close"],
                                name="QQQ Price",
                                line=dict(color="#3b82f6", width=2.2),
                            ),
                            row=1,
                            col=1,
                        )
                        fig_canary.add_trace(
                            go.Scatter(
                                x=qqq_plot.index,
                                y=qqq_plot["SMA200"],
                                name="QQQ SMA200",
                                line=dict(color="#94a3b8", width=1.6, dash="dash"),
                            ),
                            row=1,
                            col=1,
                        )

                        qqq_fast = qqq_plot[qqq_plot["CanaryEvent"]]
                        qqq_confirmed = qqq_plot[qqq_plot["ConfirmedCanaryEvent"]]
                        if not qqq_fast.empty:
                            fig_canary.add_trace(
                                go.Scatter(
                                    x=qqq_fast.index,
                                    y=qqq_fast["Close"],
                                    name="QQQ Canary",
                                    mode="markers",
                                    marker=dict(color="#f59e0b", size=9, symbol="triangle-down"),
                                ),
                                row=1,
                                col=1,
                            )
                        if not qqq_confirmed.empty:
                            fig_canary.add_trace(
                                go.Scatter(
                                    x=qqq_confirmed.index,
                                    y=qqq_confirmed["Close"],
                                    name="QQQ Confirmed",
                                    mode="markers",
                                    marker=dict(color="#e11d48", size=10, symbol="x"),
                                ),
                                row=1,
                                col=1,
                            )

                        if not signal_plot.empty:
                            dd_def = signal_plot[signal_plot["DrawdownDefenseSwitch"]]
                            dd_esc = signal_plot[signal_plot["DrawdownEscapeSwitch"]]
                            if not dd_def.empty:
                                fig_canary.add_trace(
                                    go.Scatter(
                                        x=dd_def.index,
                                        y=dd_def["QQQ_Close"],
                                        name="回撤 Defense",
                                        mode="markers",
                                        marker=dict(color="#3b82f6", size=8, symbol="circle-open"),
                                    ),
                                    row=1,
                                    col=1,
                                )
                            if not dd_esc.empty:
                                fig_canary.add_trace(
                                    go.Scatter(
                                        x=dd_esc.index,
                                        y=dd_esc["QQQ_Close"],
                                        name="回撤 Escape",
                                        mode="markers",
                                        marker=dict(color="#7c3aed", size=9, symbol="star"),
                                    ),
                                    row=1,
                                    col=1,
                                )

                        fig_canary.add_trace(
                            go.Scatter(
                                x=qqq_plot.index,
                                y=qqq_plot["Drawdown52W"],
                                name="QQQ 52W DD",
                                line=dict(color="#3b82f6", width=1.8),
                            ),
                            row=2,
                            col=1,
                        )
                        fig_canary.add_trace(
                            go.Scatter(
                                x=soxx_plot.index,
                                y=soxx_plot["Drawdown52W"],
                                name="SOXX 52W DD",
                                line=dict(color="#ea580c", width=1.8),
                            ),
                            row=2,
                            col=1,
                        )

                        soxx_fast = soxx_plot[soxx_plot["CanaryEvent"]]
                        soxx_confirmed = soxx_plot[soxx_plot["ConfirmedCanaryEvent"]]
                        if not soxx_fast.empty:
                            fig_canary.add_trace(
                                go.Scatter(
                                    x=soxx_fast.index,
                                    y=soxx_fast["Drawdown52W"],
                                    name="SOXX Canary",
                                    mode="markers",
                                    marker=dict(color="#fb923c", size=9, symbol="diamond"),
                                ),
                                row=2,
                                col=1,
                            )
                        if not soxx_confirmed.empty:
                            fig_canary.add_trace(
                                go.Scatter(
                                    x=soxx_confirmed.index,
                                    y=soxx_confirmed["Drawdown52W"],
                                    name="SOXX Confirmed",
                                    mode="markers",
                                    marker=dict(color="#dc2626", size=10, symbol="diamond-open"),
                                ),
                                row=2,
                                col=1,
                            )

                        fig_canary.add_hline(
                            y=-0.05,
                            line_dash="dash",
                            line_color="#f59e0b",
                            line_width=1.2,
                            annotation_text="-5% 首次回撤线",
                            annotation_font_color="#d97706",
                            row=2,
                            col=1,
                        )
                        fig_canary.update_layout(
                            template="plotly_white",
                            height=560,
                            title="QQQ / SOXX 5% Canary vs Drawdown Switch",
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(family="Lato, sans-serif", color="#64748b"),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                            margin=dict(r=24),
                        )
                        fig_canary.update_xaxes(gridcolor="#f1f5f9")
                        fig_canary.update_yaxes(gridcolor="#f1f5f9", row=1, col=1)
                        fig_canary.update_yaxes(gridcolor="#f1f5f9", tickformat=".0%", row=2, col=1)
                        st.plotly_chart(fig_canary, use_container_width=True)

                        col1, col2, col3 = st.columns(3)
                        qqq_latest_fast = qqq_fast.index[-1].date().isoformat() if not qqq_fast.empty else "未触发"
                        qqq_latest_confirmed = qqq_confirmed.index[-1].date().isoformat() if not qqq_confirmed.empty else "未确认"
                        soxx_latest_fast = soxx_fast.index[-1].date().isoformat() if not soxx_fast.empty else "未触发"
                        with col1:
                            st.metric("QQQ 最近 Canary", qqq_latest_fast)
                        with col2:
                            st.metric("QQQ 最近 Confirmed", qqq_latest_confirmed)
                        with col3:
                            st.metric("SOXX 最近 Canary", soxx_latest_fast)

                        summary_signals, summary_table, summary_error = load_canary_research(20)
                        if summary_error:
                            st.warning(f"5% Canary 长样本对比暂时不可用: {summary_error}")
                        elif not summary_table.empty:
                            summary_view = summary_table.copy()
                            for col in [c for c in summary_view.columns if c != "samples"]:
                                summary_view[col] = summary_view[col].map(
                                    lambda v: "-" if pd.isna(v) else f"{v:.1%}"
                                )

                            st.caption("20 年日线样本 · 观察切换信号触发后 QQQ 未来最大回撤")
                            st.dataframe(summary_view, use_container_width=True)

                            dd_def_3m = summary_table.loc["Drawdown Defense", "3m_median_dd"]
                            canary_def_3m = summary_table.loc["Canary Defense", "3m_median_dd"]
                            dd_esc_6m = summary_table.loc["Drawdown Escape", "6m_median_dd"]
                            canary_esc_6m = summary_table.loc["Canary Escape", "6m_median_dd"]

                            if pd.notna(dd_def_3m) and pd.notna(canary_def_3m) and pd.notna(dd_esc_6m) and pd.notna(canary_esc_6m):
                                canary_better = (canary_def_3m < dd_def_3m) or (canary_esc_6m < dd_esc_6m)
                                render_insight_card(
                                    "Canary 替代检验",
                                    (
                                        f"过去 20 年里，Canary Defense 触发后的 3 个月中位最大回撤为 "
                                        f"{canary_def_3m:.1%}，回撤阈值 Defense 为 {dd_def_3m:.1%}；"
                                        f"Canary Escape 触发后的 6 个月中位最大回撤为 {canary_esc_6m:.1%}，"
                                        f"回撤阈值 Escape 为 {dd_esc_6m:.1%}。"
                                    ),
                                    "warning" if canary_better else "info",
                                )
                    else:
                        st.info("近期 QQQ / SOXX 数据不足，暂时无法绘制 5% Canary 图。")

            # 聪明钱避险雷达
            if "XLP" in pivot_close and "XLY" in pivot_close:
                st.subheader("聪明钱避险雷达 (XLP/XLY)")
                xlp_xly = (pivot_close["XLP"]/pivot_close["XLY"]).dropna()
                ma20 = xlp_xly.rolling(20).mean()
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=ma20.index, y=ma20, name="XLP/XLY 20MA", line=dict(color="#f59e0b", width=2)))
                fig2.update_layout(
                    template="plotly_white", 
                    height=300, 
                    title="Defensive vs Cyclical",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Lato, sans-serif", color="#64748b"),
                )
                fig2.update_xaxes(gridcolor="#f1f5f9")
                fig2.update_yaxes(gridcolor="#f1f5f9")
                st.plotly_chart(fig2, use_container_width=True)
                if len(ma20.dropna())>5 and ma20.iloc[-1] > ma20.iloc[-5:].min()*1.05:
                    render_insight_card(
                        "防御情绪快速升温",
                        "必须消费品 (XLP) 相对 可选消费品 (XLY) 的比率在短期内快速抬升。这表明大资金正在从进攻转向防御，通常是市场回调的前兆。",
                        "info"
                    )

            # 相关性热力图
            corr_cols = [c for c in ["VOO","QQQ","TLT","SMH"] if c in pivot_close]
            close_for_corr = pivot_close[corr_cols].dropna()
            if not close_for_corr.empty and len(close_for_corr)>=30:
                recent = close_for_corr.tail(90)
                corr_mat = recent.corr()
                fig3 = px.imshow(corr_mat, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="近90日资产相关性")
                fig3.update_layout(
                    template="plotly_white", 
                    height=360,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Lato, sans-serif", color="#64748b"),
                )
                st.plotly_chart(fig3, use_container_width=True)
                if "TLT" in corr_mat and "QQQ" in corr_mat and corr_mat.loc["TLT","QQQ"]>0:
                    render_insight_card(
                        "股债相关性异常警报",
                        "长期以来 TLT (美债) 与 QQQ (纳指) 呈负相关（股债跷跷板）。近期相关性转正，可能意味着流动性风险上升，警惕股债双杀。",
                        "danger"
                    )
        else:
            st.warning("L1 数据不足，无法展示宏观/L1 分析。")

    # 跨境 ETF 溢价监控
    if active_workspace == "ARBITRAGE":
        render_premium_dashboard()

    # ═══════════════════════════════════════════════════════════════
    # 红利低波 RSI 监控 (Dividend Low-Vol RSI Monitor)
    # ═══════════════════════════════════════════════════════════════
    if active_workspace == "DIVLOWVOL":
        st.subheader("🎯 红利低波 RSI 择时监控")
        st.caption("512890.SH · 纯 RSI 机械择时 — 买入阈值 ≤47 / 卖出阈值 ≥63")

        _DLV_TICKER = "512890.SH"
        _DLV_BUY_RSI = 47.0
        _DLV_SELL_RSI = 63.0

        # --- Fetch data ---
        dlv_data = None
        dlv_error = None
        try:
            from backtesting.data import fetch_backtest_data
            dlv_raw = fetch_backtest_data(
                tickers=[_DLV_TICKER],
                years=2,
                cache_name="app_dlv_rsi_monitor",
            )
            if dlv_raw is not None and _DLV_TICKER in dlv_raw.columns and not dlv_raw[_DLV_TICKER].dropna().empty:
                dlv_data = pd.DataFrame({"Close": dlv_raw[_DLV_TICKER]}).dropna()
                # Compute Wilder's RSI(14) — same method as the strategy engine
                _dlv_delta = dlv_data["Close"].diff()
                _dlv_gains = _dlv_delta.clip(lower=0.0)
                _dlv_losses = -_dlv_delta.clip(upper=0.0)
                _dlv_avg_gain = _dlv_gains.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
                _dlv_avg_loss = _dlv_losses.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
                dlv_data["RSI"] = 100 - (100 / (1 + _dlv_avg_gain / _dlv_avg_loss))
                # Also compute MA200 for the price chart
                dlv_data["SMA_200"] = dlv_data["Close"].rolling(200).mean()
        except Exception as e:
            dlv_error = str(e)

        if dlv_data is not None and not dlv_data.empty and "RSI" in dlv_data.columns:
            latest = dlv_data.iloc[-1]
            rsi_val = latest.get("RSI")
            close_val = latest.get("Close")

            # Signal determination
            if rsi_val is not None and not pd.isna(rsi_val):
                if rsi_val <= _DLV_BUY_RSI:
                    signal_text = "🟢 买入信号"
                    signal_color = "#16a34a"
                    signal_bg = "linear-gradient(135deg, #f0fdf4, #dcfce7)"
                    signal_border = "#86efac"
                elif rsi_val >= _DLV_SELL_RSI:
                    signal_text = "🔴 卖出信号"
                    signal_color = "#dc2626"
                    signal_bg = "linear-gradient(135deg, #fef2f2, #fecaca)"
                    signal_border = "#fca5a5"
                else:
                    signal_text = "⚪️ 观望"
                    signal_color = "#64748b"
                    signal_bg = "linear-gradient(135deg, #f8fafc, #f1f5f9)"
                    signal_border = "#f1f5f9"

                # --- Signal card ---
                st.markdown(f"""
                <div style="background:{signal_bg}; padding:1.5rem; border-radius:16px;
                            border:1px solid {signal_border}; margin-bottom:1.5rem;
                            display:flex; align-items:center; gap:1.5rem;">
                    <div style="flex:1;">
                        <div style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase;
                                    letter-spacing:0.5px; font-weight:600;">512890.SH 红利低波</div>
                        <div style="font-size:2rem; font-weight:700; color:#1f2937; margin:4px 0;">¥{close_val:.4f}</div>
                    </div>
                    <div style="text-align:center;">
                        <div style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase;
                                    letter-spacing:0.5px; font-weight:600;">RSI (14)</div>
                        <div style="font-size:2.5rem; font-weight:800; color:{signal_color};">{rsi_val:.1f}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:1.3rem; font-weight:700; color:{signal_color};">{signal_text}</div>
                        <div style="font-size:0.8rem; color:#94a3b8; margin-top:2px;">买入 ≤{_DLV_BUY_RSI:.0f} / 卖出 ≥{_DLV_SELL_RSI:.0f}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # --- RSI chart ---
                rsi_series = dlv_data["RSI"].dropna()
                if not rsi_series.empty:
                    fig_rsi = go.Figure()
                    fig_rsi.add_trace(go.Scatter(
                        x=rsi_series.index, y=rsi_series,
                        name="RSI (14)",
                        line=dict(color="#8b5cf6", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(139, 92, 246, 0.08)",
                    ))
                    # Buy threshold line
                    fig_rsi.add_hline(
                        y=_DLV_BUY_RSI, line_dash="dash", line_color="#16a34a", line_width=2,
                        annotation_text=f"🟢 买入 RSI={_DLV_BUY_RSI:.0f}",
                        annotation_position="bottom right",
                        annotation_font_color="#16a34a",
                    )
                    # Sell threshold line
                    fig_rsi.add_hline(
                        y=_DLV_SELL_RSI, line_dash="dash", line_color="#dc2626", line_width=2,
                        annotation_text=f"🔴 卖出 RSI={_DLV_SELL_RSI:.0f}",
                        annotation_position="top right",
                        annotation_font_color="#dc2626",
                    )
                    fig_rsi.update_layout(
                        title="512890.SH RSI (14) 走势",
                        template="plotly_white",
                        height=400,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Lato, sans-serif", color="#64748b"),
                        xaxis=dict(gridcolor="#f1f5f9", linecolor="#f1f5f9"),
                        yaxis=dict(gridcolor="#f1f5f9", linecolor="#f1f5f9", range=[0, 100]),
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_rsi, use_container_width=True)

                # --- Price chart ---
                close_series = dlv_data["Close"].dropna()
                if not close_series.empty:
                    fig_price = go.Figure()
                    fig_price.add_trace(go.Scatter(
                        x=close_series.index, y=close_series,
                        name="512890.SH",
                        line=dict(color="#ea580c", width=2),
                    ))
                    if "SMA_200" in dlv_data.columns:
                        ma200 = dlv_data["SMA_200"].dropna()
                        fig_price.add_trace(go.Scatter(
                            x=ma200.index, y=ma200,
                            name="MA200",
                            line=dict(color="#3b82f6", width=1, dash="dot"),
                        ))
                    fig_price.update_layout(
                        title="512890.SH 价格走势",
                        template="plotly_white",
                        height=350,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Lato, sans-serif", color="#64748b"),
                        xaxis=dict(gridcolor="#f1f5f9", linecolor="#f1f5f9"),
                        yaxis=dict(gridcolor="#f1f5f9", linecolor="#f1f5f9"),
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_price, use_container_width=True)
            else:
                st.warning("⚠️ RSI 数据尚未就绪")

            # --- Quick backtest ---
            st.divider()
            st.subheader("⚡ 快速回测")
            dlv_bt_col1, dlv_bt_col2 = st.columns([1, 1])
            with dlv_bt_col1:
                dlv_bt_years = st.selectbox("回测年数", [3, 5, 10, 15], index=1, key="dlv_bt_years")
            with dlv_bt_col2:
                dlv_bt_cash = st.number_input("初始资金 (¥)", value=100_000, step=10_000, min_value=10_000, key="dlv_bt_cash")

            if st.button("🚀 运行 RSI 47/63 回测", type="primary", use_container_width=True, key="dlv_bt_run"):
                with st.spinner("⏳ 正在运行回测..."):
                    try:
                        from backtesting.models import BacktestRequest
                        from backtesting.service import run_backtest as _run_backtest

                        bt_result = _run_backtest(
                            BacktestRequest(
                                strategy_key="dividend_lowvol_rsi_only",
                                ticker_override=_DLV_TICKER,
                                years=dlv_bt_years,
                                initial_cash=float(dlv_bt_cash),
                                cache_name=f"bt_dlv_rsi_only_{dlv_bt_years}y",
                            )
                        )

                        bt_metrics = bt_result.metrics
                        # Metrics summary
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("总收益", f"{bt_metrics.get('total_return', 0):.1%}")
                        m2.metric("年化收益", f"{bt_metrics.get('cagr', 0):.1%}")
                        m3.metric("最大回撤", f"{bt_metrics.get('max_drawdown', 0):.1%}")
                        m4.metric("交易次数", f"{bt_metrics.get('total_trades', 0)}")

                        # Equity curve
                        if not bt_result.equity.empty:
                            fig_eq = go.Figure()
                            fig_eq.add_trace(go.Scatter(
                                x=bt_result.equity.index, y=bt_result.equity,
                                name="RSI 47/63 策略", line=dict(color="#8b5cf6", width=2),
                            ))
                            if not bt_result.benchmark_equity.empty:
                                fig_eq.add_trace(go.Scatter(
                                    x=bt_result.benchmark_equity.index, y=bt_result.benchmark_equity,
                                    name="Buy & Hold", line=dict(color="#94a3b8", width=1, dash="dot"),
                                ))
                            fig_eq.update_layout(
                                title="净值曲线 (RSI 47/63 vs Buy & Hold)",
                                template="plotly_white",
                                height=400,
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                font=dict(family="Lato, sans-serif", color="#64748b"),
                                xaxis=dict(gridcolor="#f1f5f9"),
                                yaxis=dict(gridcolor="#f1f5f9", tickprefix="¥"),
                                margin=dict(l=10, r=10, t=40, b=10),
                            )
                            st.plotly_chart(fig_eq, use_container_width=True)

                    except Exception as e:
                        st.error(f"❌ 回测失败: {e}")

        else:
            if dlv_error:
                st.error(f"❌ 获取 512890.SH 数据失败: {dlv_error}")
            else:
                st.warning("⚠️ 暂无 512890.SH 数据。该标的需要 TickFlow 或 AkShare 数据源，请确认已配置。")
            st.info("💡 您可以在回测实验室中选择'红利低波 纯RSI择时 (47/63)'策略进行历史回测。")

    # ═══════════════════════════════════════════════════════════════
    # 回测实验室 (Backtest Lab)
    # ═══════════════════════════════════════════════════════════════
    def _fmt_pct(v, dec=1):
        """Format percentage compactly: 159.6% / 4,544.5% / 12,345%"""
        pct = v * 100
        if abs(pct) >= 1000:
            return f"{pct:,.0f}%"
        return f"{pct:.{dec}f}%"

    def _fmt_ratio(v, dec=2):
        """Format ratio compactly: 0.77 / 12.3"""
        if abs(v) >= 100:
            return f"{v:,.0f}"
        return f"{v:.{dec}f}"

    if active_workspace == "BACKTEST":
        st.subheader("📈 回测实验室 (Backtest Lab)")
        st.caption("在经典策略之间一键回测、对比、洞察 · 所有结果自动存入本地数据库")

        from backtesting.registry import build_app_registry

        BT_STRATEGIES = build_app_registry()

        # Render the selected view only; history should not query on every run.
        bt_view = st.segmented_control(
            "回测视图",
            ["🚀 运行回测", "📋 历史记录"],
            default="🚀 运行回测",
            key="backtest_view",
            label_visibility="collapsed",
            width="stretch",
        ) or "🚀 运行回测"

        # ================================================================
        # SUB-TAB 1: Run Backtest
        # ================================================================
        if bt_view == "🚀 运行回测":
            # ── Controls Row ──
            col_strat, col_years, col_cash = st.columns([3, 1, 1])

            with col_strat:
                strategy_keys = list(BT_STRATEGIES.keys())
                strategy_names = [BT_STRATEGIES[k]["name"] for k in strategy_keys]
                selected_idx = st.selectbox(
                    "选择策略",
                    range(len(strategy_keys)),
                    format_func=lambda i: strategy_names[i],
                    key="bt_strategy_select",
                )
                selected_strategy = strategy_keys[selected_idx]

            with col_years:
                bt_years = st.selectbox("回测年数", [3, 5, 10, 15, 20], index=1, key="bt_years")

            with col_cash:
                bt_cash = st.number_input("初始资金 ($)", value=100_000, step=10_000, min_value=10_000, key="bt_cash")

            # Strategy description
            info = BT_STRATEGIES[selected_strategy]
            custom_ticker = None
            display_tickers = ", ".join(info["tickers"])
            if info.get("allow_custom_ticker"):
                custom_ticker = st.text_input(
                    "自定义标的代码",
                    value=info.get("default_ticker", ""),
                    key="bt_custom_ticker",
                    help="支持 A 股如 600000.SH，也支持美股如 QQQ",
                ).strip().upper()
                display_tickers = custom_ticker or info.get("default_ticker", "")
            st.markdown(f"""
            <div style="background: var(--bg-card, #fff); padding: 0.8rem 1.2rem; border-radius: 12px;
                        border-left: 4px solid #7c3aed; margin: 0.5rem 0 1rem 0;
                        box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                <strong style="color: #7c3aed;">{info['name']}</strong><br>
                <span style="color: #64748b; font-size: 0.9rem;">{info['desc']}</span><br>
                <span style="font-size: 0.8rem; color: #94a3b8;">标的: {display_tickers}</span>
            </div>
            """, unsafe_allow_html=True)

            option_research_only = selected_strategy in {
                "pmcc",
                "leaps_call",
                "put_credit_spread",
                "wheel",
                "hydra_pmcc",
                "hydra_pmcc_soxx",
                "hydra_v8",
            }
            if option_research_only:
                st.warning(
                    "这些期权策略当前仍基于合成期权定价（Black-Scholes + VIX/RFR 代理），结果只适合做结构比较，不应视为真实可交易业绩。"
                )

            compare_hydra_pair = False
            if selected_strategy in {"hydra_v6", "hydra_v7"}:
                compare_hydra_pair = st.toggle(
                    "⚖️ 同时对比 Hydra V6 / V7",
                    value=True,
                    key="bt_compare_hydra_pair",
                    help="使用同一份 QQQ/QLD/GLD/SOXX 数据，同时运行 V6 和 V7，直接比较收益曲线与关键指标。",
                )
            compare_option_pack = False
            if selected_strategy in {"hydra_v8", "pmcc", "leaps_call"}:
                compare_option_pack = st.toggle(
                    "⚖️ 同时对比 Hydra V8 / PMCC / LEAPS",
                    value=True,
                    key="bt_compare_option_pack",
                    help="使用同一份 QQQ/GLD/SOXX 数据，同时比较状态机 + PMCC、纯 PMCC 和纯 LEAPS 多头。",
                )

            with st.expander("⚙️ 成交与摩擦假设（默认开启 T+1 开盘 + 5bps 滑点 + RFR 现金计息）", expanded=False):
                ex_col1, ex_col2, ex_col3, ex_col4 = st.columns(4)
                with ex_col1:
                    bt_exec_timing = st.selectbox(
                        "成交时机",
                        ["next_open", "next_close", "same_close"],
                        index=0,
                        format_func=lambda v: {
                            "next_open": "T+1 开盘成交（推荐）",
                            "next_close": "T+1 收盘成交",
                            "same_close": "T 日同收盘（旧版对照）",
                        }[v],
                        key="bt_exec_timing",
                    )
                with ex_col2:
                    bt_slippage_bps = st.number_input(
                        "单边滑点 (bps)",
                        min_value=0.0,
                        max_value=100.0,
                        value=5.0,
                        step=1.0,
                        key="bt_slippage_bps",
                    )
                with ex_col3:
                    bt_commission_bps = st.number_input(
                        "单边佣金 (bps)",
                        min_value=0.0,
                        max_value=50.0,
                        value=0.0,
                        step=0.5,
                        key="bt_commission_bps",
                    )
                with ex_col4:
                    bt_cash_interest = st.selectbox(
                        "现金计息",
                        ["rfr", "none", "fixed"],
                        index=0,
                        format_func=lambda v: {
                            "rfr": "国债利率 RFR（近似 SGOV）",
                            "none": "不计息 (0%)",
                            "fixed": "固定年化 3%",
                        }[v],
                        key="bt_cash_interest",
                    )

            # ── Run Button ──
            run_clicked = st.button("🚀 运行回测", type="primary", use_container_width=True, key="bt_run")

            if run_clicked:
                with st.spinner("⏳ 正在下载数据并运行回测..."):
                    try:
                        import json as _json
                        import uuid as _uuid
                        import datetime as _dt
                        from backtesting.models import BacktestRequest
                        from backtesting.service import run_backtest
                        from backtesting.visualizer import plotly_equity_chart, plotly_monthly_heatmap
                        from backtesting.db import init_db, SessionLocal, BacktestHistory

                        cache_name = f"bt_{selected_strategy}"
                        if custom_ticker:
                            cache_name = f"{cache_name}_{custom_ticker.replace('.', '_')}"

                        result = run_backtest(
                            BacktestRequest(
                                strategy_key=selected_strategy,
                                years=bt_years,
                                initial_cash=float(bt_cash),
                                cache_name=cache_name,
                                ticker_override=custom_ticker or None,
                                execution_timing=bt_exec_timing,
                                slippage_bps=float(bt_slippage_bps),
                                commission_bps=float(bt_commission_bps),
                                cash_interest_mode=bt_cash_interest,
                                cash_interest_rate=0.03,
                                delta_rebalance=True,
                            )
                        )
                        config = result.strategy
                        data = result.data
                        equity = result.equity
                        benchmark_equity = result.benchmark_equity
                        metrics = result.metrics
                        bench_ticker = result.benchmark_ticker
                        trades = result.trades
                        active_ticker = custom_ticker or config.ticker
                        strategy_label = (
                            f"{config.name} ({active_ticker})"
                            if info.get("allow_custom_ticker")
                            else config.name
                        )
                        comparison_results = []
                        comparison_title = None

                        if compare_hydra_pair:
                            peer_strategy = "hydra_v7" if selected_strategy == "hydra_v6" else "hydra_v6"
                            comparison_results.append(run_backtest(
                                BacktestRequest(
                                    strategy_key=peer_strategy,
                                    years=bt_years,
                                    initial_cash=float(bt_cash),
                                    data=data,
                                    execution_timing=bt_exec_timing,
                                    slippage_bps=float(bt_slippage_bps),
                                    commission_bps=float(bt_commission_bps),
                                    cash_interest_mode=bt_cash_interest,
                                    cash_interest_rate=0.03,
                                    delta_rebalance=True,
                                )
                            ))
                            comparison_title = "Hydra V6 vs V7"

                        if compare_option_pack:
                            for peer_strategy in ("hydra_v8", "pmcc", "leaps_call"):
                                if peer_strategy == selected_strategy:
                                    continue
                                comparison_results.append(
                                    run_backtest(
                                        BacktestRequest(
                                            strategy_key=peer_strategy,
                                            years=bt_years,
                                            initial_cash=float(bt_cash),
                                            data=data,
                                             execution_timing=bt_exec_timing,
                                             slippage_bps=float(bt_slippage_bps),
                                             commission_bps=float(bt_commission_bps),
                                             cash_interest_mode=bt_cash_interest,
                                             cash_interest_rate=0.03,
                                             delta_rebalance=True,
                                        )
                                    )
                                )
                            comparison_title = "Hydra V8 vs PMCC vs LEAPS"

                        # ── Save to SQLite ──
                        try:
                            init_db()
                            db = SessionLocal()
                            run_id = str(_uuid.uuid4())[:8]
                            eq_json = [{"date": str(d.date() if hasattr(d, "date") else d), "value": float(v)} for d, v in zip(equity.index, equity.values)]
                            bench_json = [{"date": str(d.date() if hasattr(d, "date") else d), "value": float(v)} for d, v in zip(benchmark_equity.index, benchmark_equity.values)] if not benchmark_equity.empty else []
                            trades_json = [{"date": str(t.date), "ticker": t.ticker, "action": t.action, "quantity": t.quantity, "price": t.price, "pnl": t.pnl} for t in trades]
                            record = BacktestHistory(
                                id=run_id,
                                strategy=selected_strategy,
                                strategy_name=strategy_label,
                                years=bt_years,
                                initial_cash=float(bt_cash),
                                data_start=str(data.index.min().date()),
                                data_end=str(data.index.max().date()),
                                trading_days=len(data),
                                total_return=metrics.get("total_return"),
                                cagr=metrics.get("cagr"),
                                max_drawdown=metrics.get("max_drawdown"),
                                sharpe_ratio=metrics.get("sharpe_ratio"),
                                metrics_json=_json.dumps(metrics),
                                equity_curve_json=_json.dumps(eq_json),
                                benchmark_curve_json=_json.dumps(bench_json),
                                trades_json=_json.dumps(trades_json),
                                created_at=_dt.datetime.utcnow(),
                            )
                            db.add(record)
                            db.commit()
                            db.close()
                            st.toast(f"💾 结果已保存到数据库 (ID: {run_id})", icon="✅")
                        except Exception as db_err:
                            st.toast(f"⚠️ DB保存失败: {db_err}", icon="⚠️")

                        st.success(f"✅ 回测完成！数据范围: {data.index.min().date()} → {data.index.max().date()} ({len(data)} 交易日)")

                        # ── Metrics Cards ──
                        m1, m2, m3, m4, m5, m6 = st.columns(6)
                        m1.metric("总回报", _fmt_pct(metrics['total_return']))
                        m2.metric("年化收益", _fmt_pct(metrics['cagr']))
                        m3.metric("最大回撤", _fmt_pct(metrics['max_drawdown']))
                        m4.metric("夏普比率", _fmt_ratio(metrics['sharpe_ratio']))
                        m5.metric("索提诺比率", _fmt_ratio(metrics['sortino_ratio']))
                        m6.metric("卡尔玛比率", _fmt_ratio(metrics['calmar_ratio']))

                        # ── Execution & Friction Audit ──
                        if "execution_timing" in metrics:
                            e1, e2, e3, e4 = st.columns(4)
                            e1.metric(
                                "成交口径",
                                f"{metrics.get('execution_timing')} ({metrics.get('execution_price_source', 'close')})",
                            )
                            e2.metric("年均单边换手", f"{metrics.get('annual_turnover', 0):.2f}x")
                            e3.metric("累计摩擦损耗", f"${metrics.get('total_friction_cost', 0):,.0f}")
                            e4.metric("现金累计利息", f"${metrics.get('total_interest_earned', 0):,.0f}")

                        # ── Benchmark Comparison ──
                        if "benchmark_cagr" in metrics and bench_ticker:
                            b1, b2, b3, b4 = st.columns(4)
                            b1.metric(f"基准 ({bench_ticker}) 总回报", _fmt_pct(metrics.get('benchmark_total_return', 0)))
                            b2.metric(f"基准年化", _fmt_pct(metrics.get('benchmark_cagr', 0)))
                            b3.metric(f"基准最大回撤", _fmt_pct(metrics.get('benchmark_max_drawdown', 0)))
                            b4.metric(f"基准夏普", _fmt_ratio(metrics.get('benchmark_sharpe', 0)))

                        # ── Equity Chart ──
                        curves = {strategy_label: equity}
                        chart_title = f"{strategy_label} — {bt_years}Y (${bt_cash:,.0f})"
                        for peer_result in comparison_results:
                            curves[peer_result.strategy.name] = peer_result.equity
                        if comparison_results:
                            title_prefix = comparison_title or strategy_label
                            chart_title = f"{title_prefix} — {bt_years}Y (${bt_cash:,.0f})"
                        if bench_ticker and not benchmark_equity.empty:
                            curves[f"Buy & Hold {bench_ticker}"] = benchmark_equity
                            if not comparison_results:
                                chart_title = f"{strategy_label} vs Buy & Hold — {bt_years}Y (${bt_cash:,.0f})"
                        fig = plotly_equity_chart(
                            curves,
                            title=chart_title,
                        )
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                        if comparison_results:
                            compare_heading = "#### ⚖️ Hydra V6 / V7 对比" if compare_hydra_pair else "#### ⚖️ Hydra V8 / PMCC / LEAPS 对比"
                            st.markdown(compare_heading)
                            compare_rows = [
                                {
                                    "策略": strategy_label,
                                    "总回报": _fmt_pct(metrics.get("total_return", 0)),
                                    "年化": _fmt_pct(metrics.get("cagr", 0)),
                                    "最大回撤": _fmt_pct(metrics.get("max_drawdown", 0)),
                                    "夏普": _fmt_ratio(metrics.get("sharpe_ratio", 0)),
                                }
                            ]
                            for peer_result in comparison_results:
                                compare_rows.append(
                                    {
                                        "策略": peer_result.strategy.name,
                                        "总回报": _fmt_pct(peer_result.metrics.get("total_return", 0)),
                                        "年化": _fmt_pct(peer_result.metrics.get("cagr", 0)),
                                        "最大回撤": _fmt_pct(peer_result.metrics.get("max_drawdown", 0)),
                                        "夏普": _fmt_ratio(peer_result.metrics.get("sharpe_ratio", 0)),
                                    }
                                )
                            compare_df = pd.DataFrame(compare_rows)
                            st.dataframe(compare_df, hide_index=True, use_container_width=True)

                        # ── Trade Stats & Monthly Heatmap ──
                        col_trades, col_heatmap = st.columns(2)

                        with col_trades:
                            st.markdown("#### 📋 交易记录")
                            if trades:
                                trade_data = []
                                for t in trades:
                                    trade_data.append({
                                        "日期": str(t.date),
                                        "标的": t.ticker,
                                        "操作": t.action,
                                        "数量": t.quantity,
                                        "价格": f"${t.price:.2f}",
                                        "盈亏": f"${t.pnl:+,.0f}" if t.pnl != 0 else "-",
                                    })
                                trade_df = pd.DataFrame(trade_data)
                                st.dataframe(trade_df, height=400, hide_index=True)
                            else:
                                st.info("无交易记录")

                        with col_heatmap:
                            st.markdown("#### 📊 月度收益热力图")
                            heatmap_fig = plotly_monthly_heatmap(equity, config.name)
                            if heatmap_fig:
                                st.plotly_chart(heatmap_fig, use_container_width=True)

                        # ── Win Rate / Profit Factor (if trades exist) ──
                        if "win_rate" in metrics:
                            st.divider()
                            t1, t2, t3 = st.columns(3)
                            t1.metric("胜率", _fmt_pct(metrics['win_rate']))
                            t2.metric("盈亏比", _fmt_ratio(metrics.get('profit_factor', 0)))
                            t3.metric("总交易数", f"{metrics.get('total_trades', 0)}")

                    except Exception as e:
                        st.error(f"❌ 回测失败: {e}")
                        import traceback
                        st.code(traceback.format_exc())

        # ================================================================
        # SUB-TAB 2: History
        # ================================================================
        if bt_view == "📋 历史记录":
            st.markdown("##### 📋 回测历史记录")
            st.caption("所有通过本面板运行的回测自动存入SQLite数据库")

            try:
                import json as _json
                from backtesting.db import init_db, SessionLocal, BacktestHistory
                init_db()
                db = SessionLocal()
                records = db.query(BacktestHistory).order_by(BacktestHistory.created_at.desc()).limit(50).all()
                db.close()

                if not records:
                    st.info("📭 暂无历史记录，点击「运行回测」标签页开始你的第一次回测吧！")
                else:
                    # Summary table
                    history_data = []
                    for r in records:
                        history_data.append({
                            "ID": r.id,
                            "执行时间": r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "-",
                            "策略": r.strategy_name,
                            "年数": r.years,
                            "初始资金": f"${r.initial_cash:,.0f}",
                            "总回报": _fmt_pct(r.total_return) if r.total_return else "-",
                            "年化": _fmt_pct(r.cagr) if r.cagr else "-",
                            "最大回撤": _fmt_pct(r.max_drawdown) if r.max_drawdown else "-",
                            "夏普": _fmt_ratio(r.sharpe_ratio) if r.sharpe_ratio else "-",
                            "数据范围": f"{r.data_start} → {r.data_end}",
                        })

                    history_df = pd.DataFrame(history_data)

                    # Color the total return column
                    def _color_return(val):
                        if val == "-":
                            return ""
                        try:
                            num = float(val.replace("%", ""))
                            return "color: #16a34a; font-weight: 600" if num >= 0 else "color: #dc2626; font-weight: 600"
                        except:
                            return ""

                    styled = history_df.style.map(_color_return, subset=["总回报"])
                    st.dataframe(styled, hide_index=True, use_container_width=True)

                    # ── Load a specific run ──
                    st.divider()
                    st.markdown("##### 🔍 查看详细结果")
                    run_ids = [r.id for r in records]
                    run_labels = [f"{r.id} — {r.strategy_name} ({r.data_start} → {r.data_end})" for r in records]
                    selected_run_idx = st.selectbox("选择历史记录", range(len(run_ids)), format_func=lambda i: run_labels[i], key="bt_history_select")

                    if st.button("📂 加载详情", key="bt_load_history", use_container_width=True):
                        selected_run_id = run_ids[selected_run_idx]
                        db2 = SessionLocal()
                        rec = db2.query(BacktestHistory).filter(BacktestHistory.id == selected_run_id).first()
                        db2.close()

                        if rec:
                            loaded_metrics = _json.loads(rec.metrics_json)
                            loaded_equity = _json.loads(rec.equity_curve_json)
                            loaded_bench = _json.loads(rec.benchmark_curve_json)
                            loaded_trades = _json.loads(rec.trades_json)

                            st.success(f"✅ 已加载: {rec.strategy_name} | {rec.data_start} → {rec.data_end} | {rec.trading_days} 交易日")

                            # Metrics cards
                            m1, m2, m3, m4, m5, m6 = st.columns(6)
                            m1.metric("总回报", _fmt_pct(loaded_metrics.get('total_return', 0)))
                            m2.metric("年化收益", _fmt_pct(loaded_metrics.get('cagr', 0)))
                            m3.metric("最大回撤", _fmt_pct(loaded_metrics.get('max_drawdown', 0)))
                            m4.metric("夏普比率", _fmt_ratio(loaded_metrics.get('sharpe_ratio', 0)))
                            m5.metric("索提诺比率", _fmt_ratio(loaded_metrics.get('sortino_ratio', 0)))
                            m6.metric("卡尔玛比率", _fmt_ratio(loaded_metrics.get('calmar_ratio', 0)))

                            # Benchmark comparison
                            if loaded_metrics.get("benchmark_cagr"):
                                b1, b2, b3, b4 = st.columns(4)
                                b1.metric("基准总回报", _fmt_pct(loaded_metrics.get('benchmark_total_return', 0)))
                                b2.metric("基准年化", _fmt_pct(loaded_metrics.get('benchmark_cagr', 0)))
                                b3.metric("基准最大回撤", _fmt_pct(loaded_metrics.get('benchmark_max_drawdown', 0)))
                                b4.metric("基准夏普", _fmt_ratio(loaded_metrics.get('benchmark_sharpe', 0)))

                            # Equity curve from JSON
                            if loaded_equity:
                                from backtesting.visualizer import plotly_equity_chart
                                eq_series = pd.Series(
                                    [p["value"] for p in loaded_equity],
                                    index=pd.to_datetime([p["date"] for p in loaded_equity]),
                                )
                                bench_series = pd.Series(
                                    [p["value"] for p in loaded_bench],
                                    index=pd.to_datetime([p["date"] for p in loaded_bench]),
                                ) if loaded_bench else None

                                curves = {rec.strategy_name: eq_series}
                                if bench_series is not None:
                                    curves["Buy & Hold"] = bench_series
                                fig = plotly_equity_chart(curves, title=f"{rec.strategy_name} (历史回放)")
                                if fig:
                                    st.plotly_chart(fig, use_container_width=True)

                            # Trades table + Heatmap side by side
                            col_trades, col_heatmap = st.columns(2)

                            with col_trades:
                                if loaded_trades:
                                    st.markdown("#### 📋 交易记录")
                                    trade_df = pd.DataFrame(loaded_trades)
                                    trade_df.columns = [c.replace("date", "日期").replace("ticker", "标的").replace("action", "操作").replace("quantity", "数量").replace("price", "价格").replace("pnl", "盈亏") for c in trade_df.columns]
                                    st.dataframe(trade_df, height=400, hide_index=True)

                            with col_heatmap:
                                if loaded_equity:
                                    st.markdown("#### 📊 月度收益热力图")
                                    from backtesting.visualizer import plotly_monthly_heatmap
                                    heatmap_fig = plotly_monthly_heatmap(eq_series, rec.strategy_name)
                                    if heatmap_fig:
                                        st.plotly_chart(heatmap_fig, use_container_width=True)

                            # Win rate
                            if loaded_metrics.get("win_rate"):
                                st.divider()
                                t1, t2, t3 = st.columns(3)
                                t1.metric("胜率", _fmt_pct(loaded_metrics['win_rate']))
                                t2.metric("盈亏比", _fmt_ratio(loaded_metrics.get('profit_factor', 0)))
                                t3.metric("总交易数", f"{loaded_metrics.get('total_trades', 0)}")

            except Exception as e:
                st.error(f"❌ 加载历史记录失败: {e}")
                import traceback
                st.code(traceback.format_exc())

    # ═══════════════════════════════════════════════════════════════
    # Portfolio (我的持仓)
    # ═══════════════════════════════════════════════════════════════
    if active_workspace == "PORTFOLIO":
        st.subheader("💼 我的持仓 (Portfolio)")

        # ── Portfolio Ledger (primary) ──────────────────────────────
        from portfolio_ledger_ui import render_portfolio_ledger
        render_portfolio_ledger()

if __name__ == "__main__":
    main()
