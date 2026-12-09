"""Portfolio Ledger UI — editorial investment-journal aesthetic.

Renders 6 sub-pages inside app.py tab6:
  1. 资产概览   (Asset Overview)
  2. 当前持仓   (Current Holdings)
  3. 交易流水   (Transaction Ledger)
  4. 待审队列   (Review Queue)
  5. KB 导出    (KB Export)
  6. 支撑 / 压力 (Short-term price levels)

Design direction: hand-bound investment journal — dense data tables with
Source Code Pro tabular figures, Playfair Display Italic section subtitles,
hairline rules, and a restrained terracotta accent (#ea580c). No marketing
chrome. The page IS the ledger.
"""
from __future__ import annotations

import copy
import json
from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from portfolio_ledger.exports import build_ai_portfolio_snapshot
from portfolio_ledger.market_data import cached_price_map, market_status, refresh_market_prices
from portfolio_ledger.price_levels import PriceLevelsServiceError, calculate_portfolio_levels
from portfolio_ledger.store import LedgerStore


# ─────────────────────────────────────────────
# theme tokens — sourced from ui.theme (SOTA dark)
# ─────────────────────────────────────────────
from ui.theme import THEME as _T

INK      = _T["text"]          # #e2e8f0
INK_FAINT = _T["text_dim"]     # #64748b
INK_GHOST = _T["text_ghost"]   # #334155
PAPER    = _T["bg"]            # #0a0e1a
RULE     = _T["border"]        # rgba(255,255,255,0.08)
ACCENT   = _T["accent"]        # #00d4aa — brand
GAIN     = _T["gain"]          # #00d4aa
LOSS     = _T["loss"]          # #ff4560
WARN     = _T["warn"]          # #f59e0b
CASH     = _T["cash"]          # #38bdf8


# CSS injected via ui.theme.inject_theme() — called from render_portfolio_ledger()
_CSS = ""  # kept for backward-compat; actual styles come from SOTA theme


# ─────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────

def _store() -> LedgerStore:
    store = LedgerStore()
    store.init()
    return store


def _snapshot(store: LedgerStore) -> dict[str, Any]:
    """Cache snapshot per session so all sub-tabs share one DB read."""
    from ui.state import Keys
    key = Keys.PL_SNAPSHOT
    if key not in st.session_state:
        st.session_state[key] = build_ai_portfolio_snapshot(store)
    return st.session_state[key]


def _invalidate_cache() -> None:
    from ui.state import Keys
    st.session_state.pop(Keys.PL_SNAPSHOT, None)
    st.session_state.pop(Keys.PL_PRICED_SNAPSHOT, None)


# ─────────────────────────────────────────────
# Price enrichment (cached, network-light)
# ─────────────────────────────────────────────

@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_history(tickers: tuple[str, ...], start_date: str) -> pd.DataFrame:
    """Pull daily Close history for tickers from yfinance, business days from start_date.
    Returns a DataFrame indexed by date with one column per ticker. Cached 30 min.
    """
    clean = [t for t in tickers if t and " " not in t and t != "__CASH__"
             and not t.endswith((".SH", ".SZ"))]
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

    if hasattr(data.columns, "levels"):
        try:
            close = data["Close"]
        except Exception:
            return pd.DataFrame()
    else:
        close = data[["Close"]] if "Close" in data.columns else pd.DataFrame()
        if not close.empty and clean:
            close.columns = [clean[0].upper()]

    if hasattr(close, "columns"):
        close.columns = [str(c).upper() for c in close.columns]
    return close.ffill()


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_prices(tickers: tuple[str, ...]) -> dict[str, float]:
    """Pull last close from yfinance in one batched call.

    Cached for 10 minutes per ticker set. Failures degrade silently to {}.
    Option contracts (with spaces) and __CASH__ rows are filtered out.
    """
    clean = [t for t in tickers if t and " " not in t and t != "__CASH__"
             and not t.endswith((".SH", ".SZ"))]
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
    out: dict[str, float] = {}
    if data is None or data.empty:
        return out

    # multi-ticker → MultiIndex; single ticker → flat
    if "Close" in getattr(data.columns, "levels", [[]])[0] if hasattr(data.columns, "levels") else (
        "Close" in data.columns
    ):
        try:
            close = data["Close"]
        except Exception:
            return out
    else:
        return out

    if hasattr(close, "columns"):
        for t in close.columns:
            series = close[t].dropna()
            if not series.empty:
                out[str(t).upper()] = float(series.iloc[-1])
    else:
        # single ticker case
        series = close.dropna()
        if not series.empty and clean:
            out[clean[0].upper()] = float(series.iloc[-1])
    return out


def _priced_snapshot(store: LedgerStore, force_refresh: bool = False) -> dict[str, Any]:
    """Snapshot enriched with locally cached prices. Network access is opt-in."""
    from ui.state import Keys
    key = Keys.PL_PRICED_SNAPSHOT
    if force_refresh:
        st.session_state.pop(key, None)
    if key not in st.session_state:
        positions_raw = store.transactions()
        # collect tickers from transactions + latest snapshot
        tickers: set[str] = set()
        for tx in positions_raw:
            t = (tx.get("ticker") or "").upper()
            if t:
                tickers.add(t)
        for s in store.latest_asset_snapshot():
            t = (s.get("ticker") or "").upper()
            if t:
                tickers.add(t)
        # Opening a page must remain local-first. The explicit refresh control
        # below is the only path that invokes a remote market-data provider.
        price_map = cached_price_map(store, tickers) if tickers else {}
        st.session_state[key] = build_ai_portfolio_snapshot(store, price_map=price_map)
    return st.session_state[key]


def _market_cache_caption(status: dict[str, Any]) -> str:
    """Return a compact, privacy-safe description of local price coverage."""
    counts = status.get("counts") or {}
    total = int(counts.get("total") or 0)
    if not total:
        return "价格：本地 SQLite 缓存 · 当前没有可报价持仓 · 仅点击刷新时联网。"

    covered = total - int(counts.get("missing") or 0)
    dates = sorted(
        str(item.get("as_of_date") or "")[:10]
        for item in status.get("tickers", [])
        if item.get("as_of_date")
    )
    latest_date = dates[-1] if dates else "日期未知"
    return (
        f"价格：本地 SQLite 缓存 · 覆盖 {covered}/{total} · "
        f"新鲜 {int(counts.get('ok') or 0)} · "
        f"过期 {int(counts.get('stale') or 0)} · "
        f"缺失 {int(counts.get('missing') or 0)} · "
        f"价格日 {latest_date} · 仅点击刷新时联网。"
    )


def _fmt_usd(v: float | None, decimals: int = 2, sign: bool = True) -> str:
    if v is None or pd.isna(v):
        return "—"
    prefix = ""
    if sign and v > 0:
        prefix = "+"
    return f"{prefix}${v:,.{decimals}f}" if v >= 0 else f"-${abs(v):,.{decimals}f}"


def _fmt_pct(v: float | None, decimals: int = 1) -> str:
    if v is None or pd.isna(v):
        return "—"
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{decimals}f}%"


def _kpi_class(v: float | None) -> str:
    if v is None or pd.isna(v) or v == 0:
        return ""
    return "pl-kpi-pos" if v > 0 else "pl-kpi-neg"


def _section_header(eyebrow: str, title: str, meta: str = "") -> None:
    meta_html = f'<div class="pl-section-meta">{meta}</div>' if meta else ""
    st.markdown(
        '<div class="pl-scope">'
        f'<div class="pl-eyebrow">{eyebrow}</div>'
        f'<div class="pl-section-title">{title}</div>'
        f'{meta_html}'
        '</div>',
        unsafe_allow_html=True,
    )


def _ornament_rule(label: str = "·") -> None:
    st.markdown(f'<div class="pl-rule">{label}</div>', unsafe_allow_html=True)


_EQUITY_ASSET_TYPES = {"stock", "stocks", "equity", "etf", "股票", "基金"}


def _price_level_tickers(snap: dict[str, Any]) -> list[str]:
    """Return open stock/ETF tickers without exposing position details."""
    snapshot_types = {
        str(row.get("ticker") or "").strip().upper(): str(
            row.get("asset_type") or "stock"
        ).strip().lower()
        for row in (snap.get("latest_asset_snapshot", []) or [])
        if row.get("ticker")
    }
    tickers: set[str] = set()
    for position in snap.get("positions_from_transactions", []) or []:
        ticker = str(position.get("ticker") or "").strip().upper()
        asset_type = str(
            position.get("asset_type") or snapshot_types.get(ticker) or "stock"
        ).strip().lower()
        if position.get("open") and ticker and asset_type in _EQUITY_ASSET_TYPES:
            tickers.add(ticker)
    for row in snap.get("latest_asset_snapshot", []) or []:
        ticker = str(row.get("ticker") or "").strip().upper()
        asset_type = str(row.get("asset_type") or "stock").strip().lower()
        if float(row.get("quantity") or 0) > 0 and ticker and asset_type in _EQUITY_ASSET_TYPES:
            tickers.add(ticker)
    return sorted(tickers)


def _parse_level_tickers(value: str) -> list[str]:
    """Parse a compact comma/whitespace separated manual ticker list."""
    normalized: list[str] = []
    for item in value.replace("，", ",").replace("\n", ",").split(","):
        normalized.extend(part.strip().upper() for part in item.split() if part.strip())
    return list(dict.fromkeys(normalized))


def _zone_table_rows(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for zone in zones:
        evidence = zone.get("evidence") or {}
        components = evidence.get("score_components") or {}
        rows.append({
            "区域": f'{float(zone["low"]):.2f} - {float(zone["high"]):.2f}',
            "中点": round(float(zone["mid"]), 2),
            "距离": f'{float(zone["distance_pct"]):.2f}%',
            "评分": round(float(zone["score"]), 1),
            "置信度": str(zone.get("confidence") or "-").upper(),
            "状态": str(zone.get("state") or "-"),
            "触碰": int(zone.get("touches") or 0),
            "最近测试": zone.get("last_test") or "-",
            "失效价": round(float(zone["invalidation_price"]), 2),
            "来源": ", ".join(str(method) for method in zone.get("methods", [])),
            "触碰分": components.get("touches"),
            "反应分": components.get("favourable_reaction"),
            "量能分": components.get("relative_volume"),
            "近期分": components.get("recency"),
            "共振分": components.get("method_confluence"),
        })
    return rows


def _level_observation_conditions(result: dict[str, Any]) -> list[str]:
    """Build neutral observation conditions; stale data intentionally yields none."""
    if result.get("status") != "ok":
        return []
    conditions: list[str] = []
    for role, label, zones in (
        ("support", "支撑", result.get("support_zones", []) or []),
        ("resistance", "压力", result.get("resistance_zones", []) or []),
    ):
        for zone in zones:
            low = float(zone["low"])
            high = float(zone["high"])
            invalidation = float(zone["invalidation_price"])
            state = str(zone.get("state") or "active")
            if state == "testing":
                action = "正在测试，观察日线收盘能否确认离开该区域"
            elif state == "broken":
                action = "已出现确认突破，观察后续回踩是否维持角色互换"
            elif state == "reclaimed":
                action = "已发生结构收回，观察后续两个收盘是否延续"
            else:
                action = "保持有效，观察下一次触碰后的收盘与量能"
            invalidation_text = (
                f"下方 {invalidation:.2f}" if role == "support" else f"上方 {invalidation:.2f}"
            )
            conditions.append(
                f"{label} {low:.2f}-{high:.2f}：{action}；结构失效观察线为{invalidation_text}。"
            )
    return conditions


def _select_level_zone(
    zones: list[dict[str, Any]],
    current_price: float | None,
    role: str,
) -> dict[str, Any] | None:
    """Select the closest usable support/resistance zone for a compact summary."""
    if not zones:
        return None
    try:
        price = float(current_price) if current_price is not None else None
    except (TypeError, ValueError):
        price = None

    candidates = []
    if price is not None:
        for zone in zones:
            try:
                midpoint = float(zone["mid"])
            except (KeyError, TypeError, ValueError):
                continue
            if (role == "support" and midpoint <= price) or (
                role == "resistance" and midpoint >= price
            ):
                candidates.append(zone)
        if candidates:
            return min(candidates, key=lambda zone: abs(float(zone["mid"]) - price))

    # If price is unavailable or all zones are on the other side, retain the
    # strongest zone so the homepage still gives a useful cache-only signal.
    return max(zones, key=lambda zone: float(zone.get("score") or 0))


@st.cache_data(ttl=900, show_spinner=False)
def _cached_qqq_levels() -> dict[str, Any]:
    """Read the QQQ level result from the local daily-data cache only."""
    return calculate_portfolio_levels(
        ["QQQ"],
        cache_policy="only",
        lookback=252,
        timeout=10.0,
    )


def _render_qqq_levels_summary() -> None:
    """Render a compact, non-blocking QQQ support/resistance summary."""
    _ornament_rule("QQQ")
    _section_header(
        eyebrow="Market Watch",
        title="QQQ 支撑 / 压力",
        meta="LOCAL DAILY CACHE · NO AUTO REFRESH",
    )
    try:
        payload = _cached_qqq_levels()
    except (PriceLevelsServiceError, ValueError, OSError) as exc:
        st.caption(f"暂无法读取 QQQ 本地区域缓存：{exc}")
        return

    result = next(
        (item for item in payload.get("results", []) or []
         if str(item.get("ticker") or "").upper() == "QQQ"),
        None,
    )
    if not result:
        st.caption("本地缓存中暂无 QQQ 区域结果。")
        return

    status = str(result.get("status") or "error")
    as_of = str(result.get("as_of") or "-")
    if status == "error":
        error = str(result.get("error") or "未知错误")
        if error == "no cached OHLCV data available":
            st.caption(
                "本地缓存中暂无 QQQ 日线数据。请到“VI 支撑 / 压力”点击“刷新并计算”建立缓存；"
                "首页不会自动联网。"
            )
        else:
            st.caption(f"QQQ 区域计算失败（数据日 {as_of}）：{error}")
        return
    if status == "insufficient_data":
        st.caption(f"QQQ 日线缓存不足（数据日 {as_of}），暂不计算支撑 / 压力。")
        return
    if status == "stale":
        st.warning(f"QQQ 仅有陈旧缓存（数据日 {as_of}），以下区域仅供回看。")

    current_price = result.get("current_price")
    support = _select_level_zone(result.get("support_zones", []) or [], current_price, "support")
    resistance = _select_level_zone(
        result.get("resistance_zones", []) or [], current_price, "resistance"
    )
    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("现价", f"{float(current_price):,.2f}" if current_price is not None else "—")
    with metric_cols[1]:
        st.metric("最近支撑", _zone_compact_label(support))
    with metric_cols[2]:
        st.metric("最近压力", _zone_compact_label(resistance))
    st.caption(f"数据日：{as_of} · 仅观察条件，不生成交易指令")


def _zone_compact_label(zone: dict[str, Any] | None) -> str:
    if not zone:
        return "—"
    try:
        return f"{float(zone['low']):,.2f}–{float(zone['high']):,.2f}"
    except (KeyError, TypeError, ValueError):
        return "—"


# ═══════════════════════════════════════════════════════════════
# Page 1 — Asset Overview
# ═══════════════════════════════════════════════════════════════

def _render_asset_overview(snap: dict[str, Any]) -> None:
    summary = snap.get("summary", {}) or {}
    generated_at = snap.get("generated_at", "") or ""
    tx_count = snap.get("transaction_count", 0)
    raw_count = snap.get("raw_import_count", 0)
    positions = snap.get("positions_from_transactions", []) or []
    latest_snap = snap.get("latest_asset_snapshot", []) or []

    snap_date = latest_snap[0]["snapshot_date"] if latest_snap else None
    has_prices = any((p.get("last_price") or 0) > 0 for p in positions)

    meta_bits = []
    if generated_at:
        meta_bits.append(f"GENERATED {generated_at[:19].replace('T', ' ')}")
    if snap_date:
        meta_bits.append(f"SNAPSHOT {snap_date}")
    meta_bits.append(f"TX {tx_count} · RAW {raw_count}")

    _section_header(
        eyebrow="Folio I",
        title="资产概览",
        meta=" · ".join(meta_bits),
    )

    # ── KPI strip ──
    total_cost = float(summary.get("total_cost") or 0)
    total_value = float(summary.get("total_market_value") or 0)
    unrealized = float(summary.get("unrealized_pnl") or 0)
    realized = float(summary.get("realized_pnl") or 0)
    dividends = float(summary.get("dividends") or 0)
    total_pnl = float(summary.get("total_pnl") or 0)
    open_count = int(summary.get("open_position_count") or 0)

    upnl_pct = (unrealized / total_cost * 100) if total_cost else None

    def _kpi(label: str, value: str, sub: str = "", cls: str = "") -> str:
        sub_html = f'<div class="pl-kpi-sub">{sub}</div>' if sub else ""
        return (
            '<div class="pl-kpi">'
            f'<div class="pl-kpi-label">{label}</div>'
            f'<div class="pl-kpi-value {cls}">{value}</div>'
            f'{sub_html}'
            '</div>'
        )

    kpi_html = '<div class="pl-scope"><div class="pl-kpi-row">'
    kpi_html += _kpi("OPEN", f"{open_count}", "positions")
    kpi_html += _kpi("COST", f"${total_cost:,.0f}", "basis")
    if has_prices:
        kpi_html += _kpi("VALUE", f"${total_value:,.0f}", "mark-to-market")
        kpi_html += _kpi(
            "UNREALIZED",
            _fmt_usd(unrealized, 0),
            _fmt_pct(upnl_pct) if upnl_pct is not None else "—",
            cls=_kpi_class(unrealized),
        )
    else:
        kpi_html += _kpi("VALUE", "—", "no live prices")
        kpi_html += _kpi("UNREALIZED", "—", "no live prices")
    kpi_html += _kpi("REALIZED", _fmt_usd(realized, 0), "closed lots", cls=_kpi_class(realized))
    kpi_html += _kpi("INCOME", _fmt_usd(dividends, 0), "div + interest", cls=_kpi_class(dividends))
    kpi_html += "</div></div>"
    st.markdown(kpi_html, unsafe_allow_html=True)

    # ── completeness checks ──
    snap_only = {(s["account"], s["ticker"]) for s in latest_snap}
    tx_keys = {(p["account"], p["ticker"]) for p in positions if p.get("open")}
    snapshot_only_tickers = sorted(snap_only - tx_keys)
    missing_cost = [p for p in positions if p.get("open") and (p.get("cost_basis") or 0) == 0]

    notices = []
    if not has_prices and total_cost > 0:
        notices.append(
            ("warn",
             "<strong>无实时价格</strong> · 市值与未实现盈亏当前为 0。在主侧栏点 "
             "「📡 刷新行情」可对持仓拉 yfinance 报价。")
        )
    if snapshot_only_tickers:
        listed = ", ".join(f"{a}/{t}" for a, t in snapshot_only_tickers[:8])
        more = f" 等 {len(snapshot_only_tickers)} 项" if len(snapshot_only_tickers) > 8 else ""
        notices.append(
            ("warn",
             f"<strong>{len(snapshot_only_tickers)} 个快照持仓无交易记录</strong> · "
             f"成本基础未知：{listed}{more}")
        )
    if missing_cost:
        names = ", ".join(p["ticker"] for p in missing_cost[:8])
        notices.append(
            ("warn",
             f"<strong>{len(missing_cost)} 个持仓成本为 0</strong> · "
             f"可能缺少买入流水：{names}")
        )
    if not notices:
        notices.append(("good", "✓ 持仓与交易记录一致，无缺口待补。"))

    for kind, msg in notices:
        css = "pl-notice"
        if kind == "info":
            css += " pl-notice-info"
        elif kind == "good":
            css += " pl-notice-good"
        st.markdown(f'<div class="pl-scope"><div class="{css}">{msg}</div></div>',
                    unsafe_allow_html=True)

    _ornament_rule("✦")

    # ── ledger stats + income summary side-by-side ──
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="pl-scope"><div class="pl-eyebrow">Ledger</div>'
                    '<div class="pl-section-title" style="font-size:1.15rem">账本计数</div>'
                    '<ul class="pl-stat-list">'
                    f'<li><span class="label">交易流水</span><span class="value">{tx_count}</span></li>'
                    f'<li><span class="label">原始导入</span><span class="value">{raw_count}</span></li>'
                    f'<li><span class="label">最新快照行</span><span class="value">{len(latest_snap)}</span></li>'
                    f'<li><span class="label">开仓持仓</span><span class="value">{open_count}</span></li>'
                    f'<li><span class="label">最新快照日</span><span class="value">{snap_date or "—"}</span></li>'
                    '</ul></div>',
                    unsafe_allow_html=True)

    with col_r:
        if total_cost > 0 or realized or dividends:
            rows_html = "".join([
                f'<li><span class="label">总成本</span><span class="value">${total_cost:,.2f}</span></li>',
                f'<li><span class="label">市值</span><span class="value">{"$"+f"{total_value:,.2f}" if has_prices else "—"}</span></li>',
                f'<li><span class="label">未实现盈亏</span><span class="value" style="color:{GAIN if unrealized>0 else (LOSS if unrealized<0 else INK)}">{_fmt_usd(unrealized) if has_prices else "—"}</span></li>',
                f'<li><span class="label">已实现盈亏</span><span class="value" style="color:{GAIN if realized>0 else (LOSS if realized<0 else INK)}">{_fmt_usd(realized)}</span></li>',
                f'<li><span class="label">股息 / 利息</span><span class="value">{_fmt_usd(dividends, sign=False) if dividends else "—"}</span></li>',
                f'<li><span class="label">综合盈亏</span><span class="value" style="color:{GAIN if total_pnl>0 else (LOSS if total_pnl<0 else INK)}">{_fmt_usd(total_pnl)}</span></li>',
            ])
            st.markdown('<div class="pl-scope"><div class="pl-eyebrow">Returns</div>'
                        '<div class="pl-section-title" style="font-size:1.15rem">收益汇总</div>'
                        f'<ul class="pl-stat-list">{rows_html}</ul></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="pl-scope"><div class="pl-eyebrow">Returns</div>'
                        '<div class="pl-section-title" style="font-size:1.15rem">收益汇总</div>'
                        '<p style="color:#94a3b8;font-style:italic">尚无成本或已实现盈亏。</p></div>',
                        unsafe_allow_html=True)

    # ── per-position unrealized P&L bar ──
    open_pos = [p for p in positions if p.get("open") and (p.get("cost_basis") or 0) > 0]
    if open_pos and has_prices:
        _ornament_rule("分布")
        st.markdown('<div class="pl-scope"><div class="pl-eyebrow">Distribution</div>'
                    '<div class="pl-section-title" style="font-size:1.15rem">未实现盈亏分布</div></div>',
                    unsafe_allow_html=True)

        df_chart = pd.DataFrame([
            {
                "标的": f"{(p.get('account') or '')[:10]} · {p.get('ticker', '')}",
                "未实现盈亏": float(p.get("unrealized_pnl") or 0),
            }
            for p in open_pos
        ]).sort_values("未实现盈亏")

        colors = [LOSS if v < 0 else GAIN for v in df_chart["未实现盈亏"]]
        fig = go.Figure(go.Bar(
            x=df_chart["未实现盈亏"],
            y=df_chart["标的"],
            orientation="h",
            marker_color=colors,
            marker_line_width=0,
            text=[_fmt_usd(v, 0) for v in df_chart["未实现盈亏"]],
            textposition="outside",
            textfont=dict(family="Source Code Pro, monospace", size=11),
            hovertemplate="<b>%{y}</b><br>未实现盈亏: $%{x:,.2f}<extra></extra>",
        ))
        fig.add_vline(x=0, line_color=RULE, line_width=1)
        fig.update_layout(
            height=max(220, len(df_chart) * 26 + 80),
            margin=dict(l=10, r=80, t=10, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Lato, sans-serif", color=INK_FAINT, size=11),
            xaxis=dict(
                gridcolor=RULE, zeroline=False, tickprefix="$", tickformat=",.0f",
                title=dict(text="UNREALIZED P&L (USD)",
                           font=dict(size=10, color=INK_GHOST, family="Source Code Pro, monospace")),
            ),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", showline=False),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── richer charts: treemap + concentration + winners/losers + P&L timeline ──
    if open_pos and has_prices:
        _render_dashboard_charts(open_pos, positions, total_value)


# ─────────────────────────────────────────────
# Dashboard chart blocks (Folio I extension)
# ─────────────────────────────────────────────

def _render_dashboard_charts(open_pos: list[dict], all_positions: list[dict],
                              total_value: float) -> None:
    """Treemap + sector-style allocation + winners/losers + cumulative P&L."""
    _ornament_rule("市值地图")

    # ── 1. Treemap of holdings ──
    st.markdown(
        '<div class="pl-scope"><div class="pl-eyebrow">Composition</div>'
        '<div class="pl-section-title" style="font-size:1.15rem">市值地图（按账户·标的）</div>'
        '<div class="pl-section-meta">块大小 = 市值 · 颜色 = 未实现盈亏%</div></div>',
        unsafe_allow_html=True,
    )

    tm_rows = []
    for p in open_pos:
        mv = float(p.get("market_value") or 0)
        if mv <= 0:
            continue
        upnl_pct = float(p.get("unrealized_pnl_pct") or 0)
        tm_rows.append({
            "账户": p.get("account", "—"),
            "代码": p.get("ticker", ""),
            "市值": mv,
            "盈亏%": upnl_pct,
            "成本": float(p.get("cost_basis") or 0),
            "数量": float(p.get("quantity") or 0),
            "未实现": float(p.get("unrealized_pnl") or 0),
        })

    if tm_rows:
        tm_df = pd.DataFrame(tm_rows)
        # build hierarchical labels for treemap (Account → Ticker)
        ids = []
        labels = []
        parents = []
        values = []
        colors = []
        customdata = []

        # account roots — values are sums; color neutral
        for acct, sub in tm_df.groupby("账户"):
            ids.append(acct)
            labels.append(acct)
            parents.append("")
            values.append(float(sub["市值"].sum()))
            colors.append(0.0)
            customdata.append([float(sub["市值"].sum()), 0.0,
                               float(sub["成本"].sum()),
                               float(sub["未实现"].sum())])

        for _, r in tm_df.iterrows():
            ids.append(f"{r['账户']}/{r['代码']}")
            labels.append(r["代码"])
            parents.append(r["账户"])
            values.append(r["市值"])
            colors.append(r["盈亏%"])
            customdata.append([r["市值"], r["盈亏%"], r["成本"], r["未实现"]])

        # diverging color scale around 0
        max_abs = max(abs(min(colors)), abs(max(colors)), 1.0) if colors else 1.0
        fig_tm = go.Figure(go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            customdata=customdata,
            branchvalues="total",
            marker=dict(
                colors=colors,
                colorscale=[
                    [0.0, LOSS],
                    [0.5, "#f4f4f0"],
                    [1.0, GAIN],
                ],
                cmid=0,
                cmin=-max_abs,
                cmax=max_abs,
                line=dict(color=PAPER, width=2),
            ),
            textinfo="label+value+percent parent",
            texttemplate="<b>%{label}</b><br>$%{value:,.0f}<br>%{customdata[1]:+.1f}%",
            textfont=dict(family="Source Code Pro, monospace", size=11),
            hovertemplate=(
                "<b>%{label}</b><br>"
                "市值 $%{customdata[0]:,.2f}<br>"
                "成本 $%{customdata[2]:,.2f}<br>"
                "未实现 $%{customdata[3]:+,.2f} (%{customdata[1]:+.1f}%)"
                "<extra></extra>"
            ),
            pathbar=dict(visible=True, thickness=22),
        ))
        fig_tm.update_layout(
            height=440,
            margin=dict(l=4, r=4, t=4, b=4),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Lato, sans-serif", color=INK, size=11),
        )
        st.plotly_chart(fig_tm, use_container_width=True)

    # ── 2. Allocation Pareto + Concentration metric ──
    _ornament_rule("集中度")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown(
            '<div class="pl-scope"><div class="pl-eyebrow">Concentration</div>'
            '<div class="pl-section-title" style="font-size:1.15rem">权重排序（Pareto）</div>'
            '<div class="pl-section-meta">柱 = 仓位权重 · 折线 = 累计权重</div></div>',
            unsafe_allow_html=True,
        )

        if total_value > 0:
            pareto = sorted(
                [{"代码": p.get("ticker", ""),
                  "市值": float(p.get("market_value") or 0),
                  "权重": float(p.get("market_value") or 0) / total_value * 100}
                 for p in open_pos if (p.get("market_value") or 0) > 0],
                key=lambda r: r["权重"], reverse=True,
            )
            if pareto:
                p_df = pd.DataFrame(pareto)
                p_df["累计权重"] = p_df["权重"].cumsum()

                fig_p = go.Figure()
                fig_p.add_trace(go.Bar(
                    x=p_df["代码"],
                    y=p_df["权重"],
                    marker_color=ACCENT,
                    marker_line_width=0,
                    name="权重",
                    text=[f"{v:.1f}%" for v in p_df["权重"]],
                    textposition="outside",
                    textfont=dict(family="Source Code Pro, monospace", size=10, color=INK_FAINT),
                    hovertemplate="<b>%{x}</b><br>权重 %{y:.2f}%<extra></extra>",
                    yaxis="y",
                ))
                fig_p.add_trace(go.Scatter(
                    x=p_df["代码"],
                    y=p_df["累计权重"],
                    mode="lines+markers",
                    line=dict(color=INK, width=1.5),
                    marker=dict(size=5, color=INK),
                    name="累计",
                    yaxis="y2",
                    hovertemplate="累计 %{y:.1f}%<extra></extra>",
                ))
                # 80% reference
                fig_p.add_hline(y=80, line_color=INK_GHOST, line_dash="dot",
                                line_width=1, yref="y2",
                                annotation_text="80%", annotation_position="right",
                                annotation_font=dict(size=10, color=INK_GHOST,
                                                     family="Source Code Pro, monospace"))
                fig_p.update_layout(
                    height=320,
                    margin=dict(l=10, r=40, t=10, b=40),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Lato, sans-serif", color=INK_FAINT, size=11),
                    showlegend=False,
                    bargap=0.35,
                    xaxis=dict(showgrid=False, linecolor=RULE),
                    yaxis=dict(
                        title=dict(text="WEIGHT", font=dict(size=10, color=INK_GHOST,
                                                           family="Source Code Pro, monospace")),
                        gridcolor=RULE, ticksuffix="%", zeroline=False,
                    ),
                    yaxis2=dict(
                        overlaying="y", side="right", range=[0, 105],
                        showgrid=False, ticksuffix="%",
                        tickfont=dict(color=INK_GHOST),
                    ),
                )
                st.plotly_chart(fig_p, use_container_width=True)

    with col_right:
        # Concentration KPIs
        st.markdown(
            '<div class="pl-scope"><div class="pl-eyebrow">Risk Metrics</div>'
            '<div class="pl-section-title" style="font-size:1.15rem">集中度指标</div></div>',
            unsafe_allow_html=True,
        )
        if total_value > 0:
            weights = sorted([
                float(p.get("market_value") or 0) / total_value
                for p in open_pos if (p.get("market_value") or 0) > 0
            ], reverse=True)
            top1 = weights[0] * 100 if weights else 0
            top3 = sum(weights[:3]) * 100 if weights else 0
            top5 = sum(weights[:5]) * 100 if weights else 0
            hhi = sum(w * w for w in weights) * 10000  # Herfindahl, 0–10000

            def _conc_color(pct: float, mid: float, high: float) -> str:
                if pct >= high:
                    return LOSS
                if pct >= mid:
                    return WARN
                return GAIN

            rows_html = "".join([
                f'<li><span class="label">最大单仓 (Top 1)</span>'
                f'<span class="value" style="color:{_conc_color(top1, 20, 35)}">{top1:.1f}%</span></li>',
                f'<li><span class="label">前 3 仓合计</span>'
                f'<span class="value" style="color:{_conc_color(top3, 50, 70)}">{top3:.1f}%</span></li>',
                f'<li><span class="label">前 5 仓合计</span>'
                f'<span class="value" style="color:{_conc_color(top5, 70, 85)}">{top5:.1f}%</span></li>',
                f'<li><span class="label">HHI 指数</span>'
                f'<span class="value">{hhi:,.0f}</span></li>',
                f'<li><span class="label">有效持仓数</span>'
                f'<span class="value">{(1 / sum(w*w for w in weights)) if weights else 0:.1f}</span></li>',
            ])
            st.markdown(
                f'<div class="pl-scope"><ul class="pl-stat-list">{rows_html}</ul></div>',
                unsafe_allow_html=True,
            )
            st.caption("HHI < 1500 较分散 · 1500–2500 中等 · > 2500 高集中")
        else:
            st.markdown(
                '<p style="color:#94a3b8;font-style:italic">无市值数据。</p>',
                unsafe_allow_html=True,
            )

    # ── 3. Winners / Losers ──
    _ornament_rule("赢家 / 输家")

    col_w, col_l = st.columns(2)

    pnl_rows = sorted(
        [{
            "代码": p.get("ticker", ""),
            "账户": p.get("account", ""),
            "未实现": float(p.get("unrealized_pnl") or 0),
            "盈亏%": float(p.get("unrealized_pnl_pct") or 0),
            "市值": float(p.get("market_value") or 0),
        } for p in open_pos if (p.get("market_value") or 0) > 0],
        key=lambda r: r["未实现"],
    )
    losers = pnl_rows[:5]
    winners = list(reversed(pnl_rows[-5:]))

    def _winloss_panel(rows: list[dict], title: str, eyebrow: str, color: str) -> None:
        st.markdown(
            f'<div class="pl-scope"><div class="pl-eyebrow">{eyebrow}</div>'
            f'<div class="pl-section-title" style="font-size:1.05rem">{title}</div></div>',
            unsafe_allow_html=True,
        )
        if not rows:
            st.markdown('<p style="color:#94a3b8;font-style:italic">无数据</p>',
                        unsafe_allow_html=True)
            return
        items_html = ""
        max_abs = max((abs(r["未实现"]) for r in rows), default=1) or 1
        for r in rows:
            pct_w = abs(r["未实现"]) / max_abs * 100
            sign = "+" if r["未实现"] >= 0 else ""
            items_html += (
                '<div style="margin:0.5rem 0; padding-bottom:0.4rem; '
                f'border-bottom:1px dotted {RULE};">'
                '<div style="display:flex;justify-content:space-between;align-items:baseline;">'
                f'<span style="font-weight:700;color:{INK};font-size:0.95rem">{r["代码"]}</span>'
                f'<span style="font-family:\'Source Code Pro\',monospace;color:{color};font-weight:600;font-variant-numeric:tabular-nums">'
                f'{sign}${r["未实现"]:,.0f} <span style="color:{INK_FAINT};font-size:0.85em">({sign}{r["盈亏%"]:.1f}%)</span></span>'
                '</div>'
                f'<div style="height:4px;background:{RULE};border-radius:2px;margin-top:0.3rem;overflow:hidden">'
                f'<div style="width:{pct_w}%;height:100%;background:{color};"></div>'
                '</div>'
                f'<div style="font-size:0.75rem;color:{INK_GHOST};margin-top:0.2rem;'
                'font-family:\'Source Code Pro\',monospace;">'
                f'{r["账户"]} · MV ${r["市值"]:,.0f}</div>'
                '</div>'
            )
        st.markdown(
            f'<div class="pl-scope">{items_html}</div>',
            unsafe_allow_html=True,
        )

    with col_w:
        _winloss_panel(winners, "Top 5 赢家", "Winners", GAIN)
    with col_l:
        _winloss_panel(losers, "Top 5 输家", "Losers", LOSS)


def _render_pnl_timeline(store: LedgerStore) -> None:
    """Realized P&L cumulative timeline + cash deployed timeline."""
    txs = store.transactions()
    if not txs:
        return

    df = pd.DataFrame(txs)
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["trade_date"]).sort_values("trade_date")

    # Compute realized P&L per sell using avg-cost up to that point
    from portfolio_ledger.calculator import compute_positions  # noqa: WPS433

    # We re-run the calculator at each sell date to build a cumulative series.
    # For performance, walk transactions chronologically and replay state.
    realized_running = 0.0
    invested_running = 0.0
    timeline = []

    state: dict[tuple[str, str], dict[str, float]] = {}

    for _, tx in df.iterrows():
        action = str(tx.get("action") or "").upper()
        ticker = (tx.get("ticker") or "").upper()
        account = tx.get("account") or "default"
        qty = float(tx.get("quantity") or 0)
        price = float(tx.get("price") or 0)
        fees = float(tx.get("fees") or 0)
        amount = float(tx.get("amount") or 0)
        gross = qty * price if (qty and price) else amount
        is_option = " " in ticker
        if is_option and qty and price:
            gross = qty * price * 100

        key = (account, ticker)
        slot = state.setdefault(key, {"qty": 0.0, "cost": 0.0})

        if action == "BUY":
            slot["qty"] += qty
            slot["cost"] += gross + fees
            invested_running += gross + fees
        elif action == "SELL":
            avg = slot["cost"] / slot["qty"] if slot["qty"] else 0.0
            closed_cost = min(qty, slot["qty"]) * avg
            proceeds = gross - fees
            realized_running += proceeds - closed_cost
            slot["qty"] -= qty
            slot["cost"] -= closed_cost
            if abs(slot["qty"]) < 1e-9:
                slot["qty"] = 0.0
                slot["cost"] = 0.0
        elif action == "DIVIDEND":
            realized_running += amount or gross

        # net invested = total cost across open positions
        net_invested = sum(s["cost"] for s in state.values())
        timeline.append({
            "date": tx["trade_date"],
            "已实现累计": realized_running,
            "账面成本": net_invested,
        })

    if not timeline:
        return

    tl_df = pd.DataFrame(timeline)
    # collapse to last value per day
    tl_df = tl_df.groupby("date").last().reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=tl_df["date"],
        y=tl_df["账面成本"],
        name="账面成本",
        line=dict(color=INK_FAINT, width=1.5, dash="dot"),
        fill="tozeroy",
        fillcolor="rgba(100, 116, 139, 0.06)",
        hovertemplate="%{x|%Y-%m-%d}<br>账面成本 $%{y:,.0f}<extra></extra>",
    ))
    realized_color = [GAIN if v >= 0 else LOSS for v in tl_df["已实现累计"]]
    fig.add_trace(go.Scatter(
        x=tl_df["date"],
        y=tl_df["已实现累计"],
        name="累计已实现盈亏",
        line=dict(color=ACCENT, width=2.2),
        fill="tozeroy",
        fillcolor="rgba(234, 88, 12, 0.10)",
        hovertemplate="%{x|%Y-%m-%d}<br>累计已实现 $%{y:,.0f}<extra></extra>",
    ), secondary_y=True)

    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=10, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Lato, sans-serif", color=INK_FAINT, size=11),
        legend=dict(orientation="h", y=1.05, x=0,
                    font=dict(size=10, color=INK_FAINT)),
        hovermode="x unified",
        xaxis=dict(gridcolor=RULE, linecolor=RULE),
        yaxis=dict(
            title=dict(text="ACCOUNT COST", font=dict(size=10, color=INK_GHOST,
                                                     family="Source Code Pro, monospace")),
            gridcolor=RULE, tickprefix="$", tickformat=",.0f",
        ),
        yaxis2=dict(
            title=dict(text="CUMULATIVE REALIZED P&L",
                       font=dict(size=10, color=ACCENT,
                                 family="Source Code Pro, monospace")),
            showgrid=False, tickprefix="$", tickformat=",.0f",
            tickfont=dict(color=ACCENT),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# Page 2 — Current Holdings
# ═══════════════════════════════════════════════════════════════

def _render_holdings(snap: dict[str, Any]) -> None:
    positions = snap.get("positions_from_transactions", []) or []
    latest_snap = snap.get("latest_asset_snapshot", []) or []

    tx_keys = {(p["account"], p["ticker"]) for p in positions if p.get("open")}

    open_pos = [p for p in positions if p.get("open")]
    total_open_mv = sum((p.get("market_value") or 0) for p in open_pos
                        if (p.get("market_value") or 0) > 0)

    rows: list[dict[str, Any]] = []
    for p in open_pos:
        cost = float(p.get("cost_basis") or 0)
        qty = float(p.get("quantity") or 0)
        avg = float(p.get("avg_cost") or 0)
        mv = float(p.get("market_value") or 0)
        upnl = float(p.get("unrealized_pnl") or 0)
        upnl_pct = float(p.get("unrealized_pnl_pct") or 0)
        price = float(p.get("last_price") or 0)
        weight = (mv / total_open_mv * 100) if (total_open_mv > 0 and mv > 0) else None
        rows.append({
            "来源": "TX",
            "账户": p.get("account", ""),
            "代码": p.get("ticker", ""),
            "数量": qty,
            "均价": avg if avg else None,
            "成本": cost if cost else None,
            "现价": price if price else None,
            "市值": mv if price else None,
            "未实现": upnl if price else None,
            "盈亏%": upnl_pct if price else None,
            "权重": weight,
            "已实现": float(p.get("realized_pnl") or 0),
            "股息": float(p.get("dividends") or 0) or None,
        })

    for s in latest_snap:
        key = (s["account"], s["ticker"])
        if key not in tx_keys:
            rows.append({
                "来源": "SNAP",
                "账户": s.get("account", ""),
                "代码": s.get("ticker", ""),
                "数量": float(s.get("quantity") or 0),
                "均价": None,
                "成本": None,
                "现价": None,
                "市值": None,
                "未实现": None,
                "盈亏%": None,
                "权重": None,
                "已实现": None,
                "股息": None,
            })

    _section_header(
        eyebrow="Folio II",
        title="当前持仓",
        meta=f"{len(rows)} ROWS · TX-DERIVED {len(open_pos)} · SNAPSHOT-ONLY {len(rows) - len(open_pos)}",
    )

    if not rows:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
            '尚无开仓持仓。可通过 CLI 导入：'
            '<code>python -m portfolio_ledger import-csv &lt;file&gt; --account &lt;name&gt;</code></div></div>',
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(rows)

    # ── filter strip ──
    col_f1, col_f2, col_f3, col_f4 = st.columns([2, 2, 2, 3])
    with col_f1:
        accts = ["全部"] + sorted(df["账户"].dropna().unique().tolist())
        sel_acct = st.selectbox("账户", accts, key="hl_acct")
    with col_f2:
        srcs = ["全部", "TX", "SNAP"]
        sel_src = st.selectbox("来源", srcs, key="hl_src",
                               help="TX = 交易衍生 · SNAP = 仅快照（成本未知）")
    with col_f3:
        show_closed = st.checkbox("含已平仓", value=False, key="hl_closed")
    with col_f4:
        st.caption("交易衍生持仓含均价、市值与盈亏；快照行只有数量。")

    view = df.copy()
    if sel_acct != "全部":
        view = view[view["账户"] == sel_acct]
    if sel_src != "全部":
        view = view[view["来源"] == sel_src]

    if show_closed:
        closed = [p for p in positions
                  if not p.get("open") and (
                      (p.get("realized_pnl") or 0) != 0 or (p.get("dividends") or 0) != 0
                  )]
        if closed:
            closed_rows = [{
                "来源": "CLOSED",
                "账户": p.get("account", ""),
                "代码": p.get("ticker", ""),
                "数量": 0.0,
                "均价": None, "成本": None, "现价": None, "市值": None,
                "未实现": None, "盈亏%": None, "权重": None,
                "已实现": float(p.get("realized_pnl") or 0),
                "股息": float(p.get("dividends") or 0) or None,
            } for p in closed]
            view = pd.concat([view, pd.DataFrame(closed_rows)], ignore_index=True)

    snap_in_view = (view["来源"] == "SNAP").sum()
    if snap_in_view:
        st.markdown(
            f'<div class="pl-scope"><div class="pl-notice">'
            f'<strong>{snap_in_view} 行</strong>来自快照，无成本基础 — 列以浅色表示。</div></div>',
            unsafe_allow_html=True,
        )

    if view.empty:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
            '当前筛选无匹配持仓。</div></div>',
            unsafe_allow_html=True,
        )
        return

    # sort: TX first, then by abs unrealized desc, then ticker
    view = view.assign(_abs_upnl=view["未实现"].apply(
        lambda v: abs(v) if pd.notna(v) else float("-inf")
    )).sort_values(
        by=["来源", "_abs_upnl", "代码"],
        ascending=[True, False, True],
        na_position="last",
    ).drop(columns=["_abs_upnl"])

    def _style_row(row):
        idx = list(row.index)
        out = [""] * len(row)
        if row.get("来源") == "SNAP":
            return [f"color:{INK_GHOST}"] * len(row)
        if row.get("来源") == "CLOSED":
            return [f"color:{INK_FAINT};font-style:italic"] * len(row)
        upnl = row.get("未实现")
        if upnl is not None and not pd.isna(upnl):
            color = GAIN if upnl > 0 else (LOSS if upnl < 0 else INK_FAINT)
            for col in ("未实现", "盈亏%"):
                if col in idx:
                    out[idx.index(col)] = f"color:{color};font-weight:600"
        rpnl = row.get("已实现")
        if rpnl is not None and not pd.isna(rpnl) and rpnl != 0:
            color = GAIN if rpnl > 0 else LOSS
            if "已实现" in idx:
                out[idx.index("已实现")] = f"color:{color}"
        if "代码" in idx:
            out[idx.index("代码")] = f"font-weight:700;color:{INK}"
        return out

    fmt = {
        "数量": lambda v: f"{v:,.4g}" if pd.notna(v) and v else "—",
        "均价": lambda v: f"${v:,.4f}" if pd.notna(v) and v else "—",
        "成本": lambda v: f"${v:,.2f}" if pd.notna(v) and v else "—",
        "现价": lambda v: f"${v:,.4f}" if pd.notna(v) and v else "—",
        "市值": lambda v: f"${v:,.2f}" if pd.notna(v) and v else "—",
        "未实现": lambda v: _fmt_usd(v) if pd.notna(v) else "—",
        "盈亏%": lambda v: _fmt_pct(v) if pd.notna(v) else "—",
        "权重": lambda v: f"{v:.1f}%" if pd.notna(v) else "—",
        "已实现": lambda v: _fmt_usd(v) if pd.notna(v) and v else "—",
        "股息": lambda v: _fmt_usd(v, sign=False) if pd.notna(v) and v else "—",
    }

    styled = view.style.apply(_style_row, axis=1).format(fmt, na_rep="—")
    st.markdown('<div class="pl-scope">', unsafe_allow_html=True)
    st.dataframe(styled, use_container_width=True, hide_index=True, height=520)
    st.markdown('</div>', unsafe_allow_html=True)

    st.caption(
        f"显示 {len(view)} 行 · TX {(view['来源']=='TX').sum()} · "
        f"SNAP {(view['来源']=='SNAP').sum()} · CLOSED {(view['来源']=='CLOSED').sum()}"
    )


# ═══════════════════════════════════════════════════════════════
# Page 3 — Transaction Ledger
# ═══════════════════════════════════════════════════════════════

def _render_transactions(store: LedgerStore) -> None:
    txs = store.transactions()

    _section_header(
        eyebrow="Folio III",
        title="交易流水",
        meta=f"{len(txs)} ENTRIES · LEDGER OF RECORD",
    )

    if not txs:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
            '尚无交易记录。可用 CLI 导入：<br>'
            '<code style="font-size:0.85em">python -m portfolio_ledger import-csv &lt;file&gt; --account &lt;name&gt;</code><br>'
            '<code style="font-size:0.85em">python -m portfolio_ledger import-schwab-email &lt;dir&gt;</code>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(txs)
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.date

    # ── filter strip ──
    col1, col2, col3, col4, col5 = st.columns([2, 2, 2, 2, 1.5])
    with col1:
        tickers = ["全部"] + sorted([t for t in df["ticker"].dropna().unique() if t])
        sel_ticker = st.selectbox("代码", tickers, key="tx_ticker")
    with col2:
        accounts = ["全部"] + sorted(df["account"].dropna().unique().tolist())
        sel_account = st.selectbox("账户", accounts, key="tx_account")
    with col3:
        actions = ["全部"] + sorted(df["action"].dropna().unique().tolist())
        sel_action = st.selectbox("操作", actions, key="tx_action")
    with col4:
        brokers = ["全部"] + sorted(df["broker"].dropna().unique().tolist())
        sel_broker = st.selectbox("券商", brokers, key="tx_broker")
    with col5:
        low_conf = st.checkbox("仅低置信度", key="tx_low_conf",
                               help="只显示 confidence < 90%")

    col_d1, col_d2, _ = st.columns([1.5, 1.5, 4])
    valid_dates = df["trade_date"].dropna()
    min_date = valid_dates.min() if not valid_dates.empty else date(2020, 1, 1)
    max_date = valid_dates.max() if not valid_dates.empty else date.today()
    with col_d1:
        start_date = st.date_input("开始", value=min_date, key="tx_start")
    with col_d2:
        end_date = st.date_input("结束", value=max_date, key="tx_end")

    mask = pd.Series([True] * len(df))
    if sel_ticker != "全部":
        mask &= df["ticker"] == sel_ticker
    if sel_account != "全部":
        mask &= df["account"] == sel_account
    if sel_action != "全部":
        mask &= df["action"] == sel_action
    if sel_broker != "全部":
        mask &= df["broker"] == sel_broker
    if low_conf:
        mask &= df["confidence"].fillna(1.0) < 0.9
    mask &= (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)

    filtered = df[mask].copy()

    if filtered.empty:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
            '没有符合条件的记录。</div></div>',
            unsafe_allow_html=True,
        )
        return

    # ── filtered summary metrics (subtle) ──
    buy_count = (filtered["action"] == "BUY").sum()
    sell_count = (filtered["action"] == "SELL").sum()
    cash_count = filtered["action"].isin(
        ["DIVIDEND", "INTEREST", "FEE", "DEPOSIT", "WITHDRAWAL", "TAX", "TRANSFER"]
    ).sum()
    avg_conf = filtered["confidence"].fillna(1.0).mean()
    st.markdown(
        f'<div class="pl-scope"><div class="pl-section-meta" style="margin-bottom:0.6rem">'
        f'SHOWING {len(filtered)}/{len(df)} · BUY {buy_count} · SELL {sell_count} · '
        f'CASH/EVENT {cash_count} · AVG CONF {avg_conf:.0%}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── styled table ──
    show_cols = ["trade_date", "broker", "account", "ticker", "action",
                 "quantity", "price", "fees", "amount", "currency",
                 "source_type", "confidence", "notes"]
    show_cols = [c for c in show_cols if c in filtered.columns]
    show = filtered[show_cols].copy()

    rename = {
        "trade_date": "日期", "broker": "券商", "account": "账户",
        "ticker": "代码", "action": "操作", "quantity": "数量",
        "price": "价格", "fees": "费用", "amount": "金额",
        "currency": "币种", "source_type": "来源", "confidence": "置信",
        "notes": "备注",
    }
    show = show.rename(columns=rename)
    show = show.sort_values("日期", ascending=False)

    def _style_action(val):
        if val == "BUY":
            return f"color:{GAIN};font-weight:700"
        if val == "SELL":
            return f"color:{LOSS};font-weight:700"
        if val == "DIVIDEND":
            return f"color:{CASH};font-weight:600"
        if val in ("INTEREST", "DEPOSIT"):
            return f"color:{CASH}"
        return f"color:{INK_FAINT}"

    def _style_conf(val):
        if pd.isna(val):
            return ""
        if val >= 0.9:
            return f"color:{GAIN}"
        if val >= 0.7:
            return f"color:{WARN};font-weight:600"
        return f"color:{LOSS};font-weight:700"

    def _style_amount(val):
        if pd.isna(val) or val == 0:
            return ""
        return f"color:{INK};font-weight:600"

    fmt = {
        "数量": lambda v: f"{v:,.4g}" if pd.notna(v) and v else "—",
        "价格": lambda v: f"${v:,.4f}" if pd.notna(v) and v else "—",
        "费用": lambda v: f"${v:,.2f}" if pd.notna(v) and v else "—",
        "金额": lambda v: f"${v:,.2f}" if pd.notna(v) and v else "—",
        "置信": lambda v: f"{v:.0%}" if pd.notna(v) else "—",
    }

    styled = (
        show.style
        .map(_style_action, subset=["操作"])
        .map(_style_conf, subset=["置信"])
        .map(_style_amount, subset=["金额"])
        .format(fmt, na_rep="—")
    )
    # bold ticker
    styled = styled.map(lambda v: f"color:{INK};font-weight:700" if pd.notna(v) and v else "",
                        subset=["代码"])

    st.markdown('<div class="pl-scope">', unsafe_allow_html=True)
    st.dataframe(styled, use_container_width=True, hide_index=True, height=560)
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# Page 4 — Review Queue
# ═══════════════════════════════════════════════════════════════

def _render_review_queue(store: LedgerStore) -> None:
    raw_imports = store.raw_imports()

    queue: list[dict[str, Any]] = []
    for r in raw_imports:
        status = r.get("status", "")
        parsed_str = r.get("parsed_json", "{}")
        try:
            parsed = json.loads(parsed_str) if isinstance(parsed_str, str) else parsed_str
        except Exception:
            parsed = {}
        conf = parsed.get("confidence", 1.0)
        if status == "needs_review" or (isinstance(conf, (int, float)) and conf < 0.9):
            queue.append({**r, "_parsed": parsed, "_confidence": float(conf)})

    total = len(raw_imports)
    pending = len(queue)
    cleared = total - pending

    _section_header(
        eyebrow="Folio IV",
        title="待审队列",
        meta=f"{pending} PENDING · {cleared} CLEARED · {total} TOTAL",
    )

    # ── status strip ──
    pending_cls = "pl-kpi-neg" if pending else ""
    kpi_html = (
        '<div class="pl-scope">'
        '<div class="pl-kpi-row" style="grid-template-columns:repeat(3,1fr)">'
        f'<div class="pl-kpi"><div class="pl-kpi-label">RAW IMPORTS</div>'
        f'<div class="pl-kpi-value">{total}</div></div>'
        f'<div class="pl-kpi"><div class="pl-kpi-label">NEEDS REVIEW</div>'
        f'<div class="pl-kpi-value {pending_cls}">{pending}</div></div>'
        f'<div class="pl-kpi"><div class="pl-kpi-label">CLEARED</div>'
        f'<div class="pl-kpi-value pl-kpi-pos">{cleared}</div></div>'
        '</div></div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    if total == 0:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
            '尚无原始导入记录。导入 Schwab 邮件后，低置信度的解析将出现在这里待人工核对。'
            '</div></div>',
            unsafe_allow_html=True,
        )
        return

    if not queue:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-good">'
            '✓ 所有解析记录置信度 ≥ 90%，且无 <code>needs_review</code> 标记。'
            '</div></div>',
            unsafe_allow_html=True,
        )
        return

    _ornament_rule("待审")

    SUPPORTED_ACTIONS = ["BUY", "SELL", "DIVIDEND", "INTEREST", "FEE",
                         "DEPOSIT", "WITHDRAWAL", "TAX", "TRANSFER"]

    for i, item in enumerate(queue):
        conf = item["_confidence"]
        status = item.get("status", "")
        broker = item.get("broker", "")
        account = item.get("account", "")
        source_id = item.get("source_id", "") or ""
        created_at = (item.get("created_at", "") or "")[:19].replace("T", " ")
        raw_id = item.get("id", "")
        parsed = item["_parsed"]

        badge_color = LOSS if conf < 0.7 else WARN
        ident = source_id or raw_id[:14]
        label = f"⟦{conf:.0%}⟧  {broker or '—'} / {account or '—'}  ·  {ident}  ·  {created_at}"

        with st.expander(label, expanded=(i == 0)):
            col_l, col_r = st.columns([3, 2])

            with col_l:
                missing = parsed.get("missing_fields", []) or []
                warnings = parsed.get("warnings", []) or []

                meta_html = (
                    f'<div class="pl-scope">'
                    f'<div class="pl-section-meta">'
                    f'STATUS <span style="color:{INK}">{status or "—"}</span> &nbsp; '
                    f'CONFIDENCE <span style="color:{badge_color};font-weight:700">{conf:.0%}</span>'
                    f'</div></div>'
                )
                st.markdown(meta_html, unsafe_allow_html=True)

                if missing:
                    st.markdown(
                        f'<div class="pl-scope"><div class="pl-notice">'
                        f'<strong>缺失字段：</strong>{", ".join(missing)}</div></div>',
                        unsafe_allow_html=True,
                    )
                for w in warnings:
                    st.markdown(
                        f'<div class="pl-scope"><div class="pl-notice">{w}</div></div>',
                        unsafe_allow_html=True,
                    )

                tx = parsed.get("transaction") or {}
                txs_list = parsed.get("transactions") or []
                all_txs = txs_list if txs_list else ([tx] if tx else [])

                if all_txs:
                    st.markdown('<div class="pl-scope"><div class="pl-eyebrow">'
                                'Parsed</div><div class="pl-section-title" style="font-size:1rem">'
                                '解析结果</div></div>', unsafe_allow_html=True)
                    tx_df = pd.DataFrame(all_txs)
                    cols = [c for c in ["trade_date", "ticker", "action",
                                        "quantity", "price", "fees", "amount", "currency"]
                            if c in tx_df.columns]
                    if cols:
                        st.dataframe(tx_df[cols], hide_index=True, use_container_width=True)

            with col_r:
                st.markdown('<div class="pl-scope"><div class="pl-eyebrow">'
                            'Correct</div><div class="pl-section-title" style="font-size:1rem">'
                            '手动修正</div>'
                            '<div class="pl-section-meta">提交后写入交易并标记为已审</div></div>',
                            unsafe_allow_html=True)

                first_tx = all_txs[0] if all_txs else {}

                # form must be unique per item
                with st.form(key=f"rv_form_{raw_id}_{i}"):
                    f_date = st.text_input("日期 (YYYY-MM-DD)",
                                           value=first_tx.get("trade_date", "") or "",
                                           key=f"rv_d_{i}")
                    f_ticker = st.text_input("代码",
                                             value=(first_tx.get("ticker", "") or "").upper(),
                                             key=f"rv_t_{i}")
                    cur_action = first_tx.get("action", "BUY") or "BUY"
                    if cur_action not in SUPPORTED_ACTIONS:
                        cur_action = "BUY"
                    f_action = st.selectbox(
                        "操作", SUPPORTED_ACTIONS,
                        index=SUPPORTED_ACTIONS.index(cur_action),
                        key=f"rv_a_{i}",
                    )
                    qcol, pcol = st.columns(2)
                    with qcol:
                        f_qty = st.number_input(
                            "数量", value=float(first_tx.get("quantity") or 0),
                            step=1.0, format="%.4f", key=f"rv_q_{i}",
                        )
                    with pcol:
                        f_price = st.number_input(
                            "价格", value=float(first_tx.get("price") or 0),
                            step=0.01, format="%.4f", key=f"rv_p_{i}",
                        )
                    fcol, acol = st.columns(2)
                    with fcol:
                        f_fees = st.number_input(
                            "费用", value=float(first_tx.get("fees") or 0),
                            step=0.01, format="%.2f", key=f"rv_f_{i}",
                        )
                    with acol:
                        f_amount = st.number_input(
                            "金额", value=float(first_tx.get("amount") or 0),
                            step=0.01, format="%.2f", key=f"rv_am_{i}",
                        )

                    btn_col1, btn_col2 = st.columns(2)
                    submitted = btn_col1.form_submit_button("✓ 修正并导入", type="primary")
                    skip = btn_col2.form_submit_button("✗ 标记忽略")

                    if submitted:
                        from portfolio_ledger.models import TransactionInput
                        try:
                            tx_input = TransactionInput(
                                broker=broker or "manual",
                                account=account or "default",
                                trade_date=f_date,
                                ticker=f_ticker.upper().strip(),
                                action=f_action,
                                quantity=f_qty,
                                price=f_price,
                                fees=f_fees,
                                amount=f_amount,
                                source_type="manual_correction",
                                source_id=raw_id,
                                confidence=1.0,
                                notes=f"reviewed from raw_import {raw_id}",
                            )
                            store.upsert_transaction(tx_input)
                            store.conn.execute(
                                "UPDATE raw_imports SET status='reviewed' WHERE id=?",
                                (raw_id,),
                            )
                            store.conn.commit()
                            _invalidate_cache()
                            st.success(f"✓ 已导入 {f_ticker} {f_action} 并标记为已审。")
                            st.rerun()
                        except Exception as e:
                            st.error(f"导入失败: {e}")

                    if skip:
                        try:
                            store.conn.execute(
                                "UPDATE raw_imports SET status='ignored' WHERE id=?",
                                (raw_id,),
                            )
                            store.conn.commit()
                            _invalidate_cache()
                            st.info(f"已标记忽略：{ident}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"标记失败: {e}")


# ═══════════════════════════════════════════════════════════════
# Page 5 — KB Export
# ═══════════════════════════════════════════════════════════════

def _mask_account(s: str) -> str:
    if not s or len(s) <= 4:
        return s or ""
    return s[:4] + "***"


def _sanitize_for_export(payload: dict) -> dict:
    """Strip privacy-sensitive fields and mask account numbers."""
    p = copy.deepcopy(payload)
    p.pop("db_path", None)
    p.pop("privacy_boundary", None)
    for pos in p.get("positions_from_transactions", []) or []:
        pos["account"] = _mask_account(pos.get("account", ""))
    for s in p.get("latest_asset_snapshot", []) or []:
        s["account"] = _mask_account(s.get("account", ""))
        s.pop("source_hash", None)
        s.pop("id", None)
    return p


def _build_markdown(snap: dict) -> str:
    summary = snap.get("summary", {}) or {}
    positions = snap.get("positions_from_transactions", []) or []
    snap_items = snap.get("latest_asset_snapshot", []) or []
    generated_at = (snap.get("generated_at", "") or "")[:19].replace("T", " ")

    lines = [
        f"# Portfolio Snapshot — {date.today().isoformat()}",
        "",
        f"_Generated: {generated_at}_",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| Open Positions | {summary.get('open_position_count', 0)} |",
        f"| Total Cost | ${summary.get('total_cost', 0):,.2f} |",
        f"| Market Value | ${summary.get('total_market_value', 0):,.2f} |",
        f"| Unrealized P&L | {_fmt_usd(summary.get('unrealized_pnl', 0))} |",
        f"| Realized P&L | {_fmt_usd(summary.get('realized_pnl', 0))} |",
        f"| Dividends / Interest | {_fmt_usd(summary.get('dividends', 0), sign=False)} |",
        f"| Total P&L | {_fmt_usd(summary.get('total_pnl', 0))} |",
        "",
    ]

    open_pos = [p for p in positions if p.get("open")]
    if open_pos:
        lines += [
            f"## Open Positions ({len(open_pos)})",
            "",
            "| Account | Ticker | Qty | Avg Cost | Cost Basis | Market Value | Unrealized P&L |",
            "|---------|--------|----:|---------:|-----------:|-------------:|---------------:|",
        ]
        for p in sorted(open_pos, key=lambda x: (x.get("account", ""), x.get("ticker", ""))):
            mv = p.get("market_value") or 0
            upnl = p.get("unrealized_pnl") or 0
            lines.append(
                f"| {p.get('account','')} | **{p.get('ticker','')}** "
                f"| {p.get('quantity', 0):,.4g} "
                f"| ${p.get('avg_cost', 0):,.4f} "
                f"| ${p.get('cost_basis', 0):,.2f} "
                f"| {'$'+f'{mv:,.2f}' if mv else '—'} "
                f"| {_fmt_usd(upnl) if mv else '—'} |"
            )
        lines.append("")

    if snap_items:
        lines += [
            f"## Latest Snapshot Holdings ({len(snap_items)})",
            "",
            "| Account | Ticker | Qty | Type | Date |",
            "|---------|--------|----:|:-----|:----:|",
        ]
        for s in snap_items:
            lines.append(
                f"| {s.get('account','')} | **{s.get('ticker','')}** "
                f"| {s.get('quantity', 0):,.4g} "
                f"| {s.get('asset_type','')} "
                f"| {s.get('snapshot_date','')} |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        f"_Schema: {snap.get('schema', '—')} · "
        f"Tx count: {snap.get('transaction_count', 0)} · "
        f"Raw imports: {snap.get('raw_import_count', 0)}_",
        "_Account numbers masked. Raw broker emails are never included._",
        "",
    ]
    return "\n".join(lines)


def _render_kb_export(snap: dict[str, Any]) -> None:
    _section_header(
        eyebrow="Folio V",
        title="知识库导出",
        meta="ACCOUNTS MASKED · NO RAW EMAIL · NO SECRETS",
    )

    st.markdown(
        '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
        '生成紧凑快照供 Obsidian / AI 助手使用。账号尾号会被掩码 (<code>Schwab-9958</code> → '
        '<code>Schw***</code>)，原始邮件正文与 source_hash 不导出。'
        '</div></div>',
        unsafe_allow_html=True,
    )

    fmt_choice = st.radio("格式", ["JSON", "Markdown"], horizontal=True, key="kb_fmt")

    sanitized = _sanitize_for_export(snap)

    if fmt_choice == "JSON":
        output = json.dumps(sanitized, ensure_ascii=False, indent=2, sort_keys=True)
        filename = f"portfolio_snapshot_{date.today().isoformat()}.json"
        mime = "application/json"
        lang = "json"
    else:
        output = _build_markdown(sanitized)
        filename = f"portfolio_snapshot_{date.today().isoformat()}.md"
        mime = "text/markdown"
        lang = "markdown"

    col_dl, col_meta = st.columns([1, 3])
    with col_dl:
        st.download_button(
            f"⬇ 下载 .{lang}",
            data=output,
            file_name=filename,
            mime=mime,
            key=f"kb_dl_{lang}",
            use_container_width=True,
        )
    with col_meta:
        st.markdown(
            f'<div class="pl-scope"><div class="pl-section-meta">'
            f'{len(output):,} CHARS · {filename}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    st.code(output, language=lang)


# ═══════════════════════════════════════════════════════════════
# Page 6 — Short-term support / resistance
# ═══════════════════════════════════════════════════════════════

def _render_price_levels(snap: dict[str, Any]) -> None:
    holdings = _price_level_tickers(snap)
    _section_header(
        eyebrow="Folio VI",
        title="短期支撑 / 压力",
        meta="DAILY OHLCV · 252 COMPLETE BARS · LOCAL CALCULATOR",
    )
    st.caption(
        "区域由日线 ATR、确认枢轴、高低点、均线与跳空边界合成；这里只展示观察条件，不生成交易指令。"
    )

    c1, c2 = st.columns([3, 2])
    with c1:
        manual_value = st.text_input(
            "手工代码",
            key="pl_levels_manual_tickers",
            placeholder="例如 MU, NVDA",
            help="逗号或空格分隔；手工代码可与当前持仓合并。",
        )
    with c2:
        include_holdings = st.checkbox(
            f"包含当前股票 / ETF 持仓（{len(holdings)}）",
            value=True,
            key="pl_levels_include_holdings",
        )

    manual = _parse_level_tickers(manual_value)
    selected = list(dict.fromkeys((holdings if include_holdings else []) + manual))
    if selected:
        st.caption("本次标的：" + " · ".join(selected))
    else:
        st.info("没有可分析的股票 / ETF 持仓，请输入至少一个 ticker。")
        return

    b1, b2, spacer = st.columns([1.5, 1.5, 5])
    with b1:
        read_cache = st.button(
            "读取本地结果",
            key="pl_levels_read_cache",
            use_container_width=True,
            help="只读取本地日线缓存，不访问行情提供商。",
        )
    with b2:
        refresh = st.button(
            "刷新并计算",
            key="pl_levels_refresh",
            type="primary",
            use_container_width=True,
            help="刷新日线数据后重新计算，单个提供商失败时会自动故障切换。",
        )

    request_key = "_pl_levels_payload:" + ",".join(selected)
    payload = st.session_state.get(request_key)
    if read_cache or refresh:
        policy = "refresh" if refresh else "only"
        try:
            with st.spinner("正在刷新行情并计算…" if refresh else "正在读取本地计算结果…"):
                payload = calculate_portfolio_levels(
                    selected,
                    cache_policy=policy,
                    lookback=252,
                    timeout=90.0,
                )
            st.session_state[request_key] = payload
        except (PriceLevelsServiceError, ValueError) as exc:
            st.error(f"支撑 / 压力计算失败：{exc}")
            return

    if payload is None:
        st.markdown(
            '<div class="pl-scope"><div class="pl-notice pl-notice-info">'
            '点击“读取本地结果”查看缓存；需要更新到最新完整交易日时，再使用“刷新并计算”。'
            '</div></div>',
            unsafe_allow_html=True,
        )
        return

    generated_at = str(payload.get("generated_at") or "-")
    source = str(payload.get("source") or "daily_stock_analysis")
    st.caption(f"生成时间：{generated_at} · 来源：{source} · 计算口径：拆股复权日线")
    for warning in payload.get("warnings", []) or []:
        st.warning(str(warning))
    for error in payload.get("errors", []) or []:
        st.error(str(error))

    for result in payload.get("results", []) or []:
        ticker = str(result.get("ticker") or "UNKNOWN")
        status = str(result.get("status") or "error")
        as_of = str(result.get("as_of") or "-")
        with st.expander(f"{ticker} · 数据日 {as_of} · {status.upper()}", expanded=True):
            if status == "stale":
                st.warning("当前仅有陈旧缓存。历史区域仍展示，但观察条件已隐藏。")
            elif status == "insufficient_data":
                st.info(result.get("error") or "完整日线少于 120 根，暂不计算区域。")
            elif status == "error":
                st.error(result.get("error") or "该标的计算失败。")

            metrics = st.columns(5)
            metric_values = (
                ("现价", result.get("current_price")),
                ("ATR14", result.get("atr14")),
                ("MA20", result.get("ma20")),
                ("MA50", result.get("ma50")),
                ("数据时点", result.get("as_of")),
            )
            for column, (label, value) in zip(metrics, metric_values):
                with column:
                    if isinstance(value, (int, float)):
                        st.metric(label, f"{value:,.2f}")
                    else:
                        st.metric(label, value or "-")

            support_col, resistance_col = st.columns(2)
            for column, title, zones in (
                (support_col, "支撑区域", result.get("support_zones", []) or []),
                (resistance_col, "压力区域", result.get("resistance_zones", []) or []),
            ):
                with column:
                    st.markdown(f"**{title}**")
                    rows = _zone_table_rows(zones)
                    if rows:
                        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                    else:
                        st.caption("暂无满足最低触碰 / 共振条件的区域。")

            conditions = _level_observation_conditions(result)
            if conditions:
                st.markdown("**观察条件**")
                for condition in conditions:
                    st.markdown(f"- {condition}")
            for warning in result.get("warnings", []) or []:
                st.warning(str(warning))


# ═══════════════════════════════════════════════════════════════
# Public entry point — called from app.py tab6
# ═══════════════════════════════════════════════════════════════

def render_portfolio_ledger() -> None:
    """Render the full portfolio ledger UI inside the current Streamlit context."""

    # inject SOTA theme (idempotent)
    from ui.theme import inject_theme
    inject_theme()

    # opening masthead — editorial, not a landing screen
    masthead = (
        '<div class="pl-scope" style="margin: 0.5rem 0 0.4rem 0;">'
        '<div style="display:flex; align-items:baseline; justify-content:space-between;'
        f'border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE};'
        'padding: 0.7rem 0;">'
        '<div>'
        "<div style=\"font-family:'Playfair Display',serif; font-style:italic;"
        f'color:{ACCENT}; font-size:0.9rem; letter-spacing:0.04em;">'
        'Personal Portfolio Ledger'
        '</div>'
        "<div style=\"font-family:'Playfair Display',serif; font-weight:600;"
        f'font-size:1.85rem; color:{INK}; line-height:1.1; margin-top:0.1rem;">'
        '投资札记 · 本地账本'
        '</div>'
        '</div>'
        "<div style=\"font-family:'Source Code Pro',monospace; font-size:0.72rem;"
        f'color:{INK_GHOST}; text-transform:uppercase; letter-spacing:0.18em;'
        'text-align:right; line-height:1.6;">'
        f'READ-ONLY VIEW<br>SQLite · {date.today().isoformat()}'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(masthead, unsafe_allow_html=True)

    try:
        store = _store()
    except Exception as e:
        st.error(f"无法打开账本数据库: {e}")
        return

    # Prices are read from SQLite on page load. The provider is contacted only
    # after the user explicitly asks for a refresh.
    try:
        cache_status = market_status(store)
    except Exception as e:
        cache_status = {"counts": {}, "tickers": []}
        st.warning(f"无法读取行情缓存状态：{e}")

    col_caption, col_btn = st.columns([5, 1])
    with col_caption:
        st.caption(
            "数据来源：portfolio_ledger SQLite · "
            f"{_market_cache_caption(cache_status)} · 不下单，不上传。"
        )
    with col_btn:
        refresh_requested = st.button(
            "↻ 刷新行情",
            key="pl_refresh",
            use_container_width=True,
            help="显式联网刷新持仓行情；失败时保留原有本地缓存",
        )

    if refresh_requested:
        with st.spinner("正在刷新行情并写入本地缓存…"):
            try:
                refresh_result = refresh_market_prices(store)
                _invalidate_cache()
                _fetch_prices.clear()
                failures = refresh_result.get("failures") or {}
                refreshed = len(refresh_result.get("prices") or {})
                if failures:
                    st.warning(
                        f"行情已更新 {refreshed} 只，{len(failures)} 只获取失败；"
                        "失败项继续使用原有本地缓存。"
                    )
                else:
                    st.success(f"行情已更新 {refreshed} 只，并已写入本地缓存。")
                cache_status = market_status(store)
            except Exception as e:
                _invalidate_cache()
                st.warning(f"行情刷新失败，继续使用原有本地缓存：{e}")

    try:
        snap = _priced_snapshot(store)
    except Exception as e:
        st.error(f"无法读取账本快照: {e}")
        store.close()
        return

    # Render only the selected folio. st.tabs executes all six views on every rerun.
    st.markdown('<div class="pl-scope">', unsafe_allow_html=True)
    folio_options = [
        "I  资产概览",
        "II  当前持仓",
        "III  交易流水",
        "IV  待审队列",
        "V  知识库导出",
        "VI  支撑 / 压力",
    ]
    active_folio = st.segmented_control(
        "持仓视图",
        folio_options,
        default="I  资产概览",
        key="portfolio_folio",
        label_visibility="collapsed",
        width="stretch",
    ) or "I  资产概览"
    st.markdown('</div>', unsafe_allow_html=True)

    if active_folio == "I  资产概览":
        _render_asset_overview(snap)
        _render_qqq_levels_summary()
        # P&L timeline reads transactions directly from store
        if snap.get("transaction_count", 0) > 0:
            _ornament_rule("时间序列")
            st.markdown(
                '<div class="pl-scope"><div class="pl-eyebrow">Timeline</div>'
                '<div class="pl-section-title" style="font-size:1.15rem">累计已实现盈亏 vs 账面成本</div>'
                '<div class="pl-section-meta">每笔交易后的实时累计</div></div>',
                unsafe_allow_html=True,
            )
            _render_pnl_timeline(store)
    if active_folio == "II  当前持仓":
        _render_holdings(snap)
    if active_folio == "III  交易流水":
        _render_transactions(store)
    if active_folio == "IV  待审队列":
        _render_review_queue(store)
    if active_folio == "V  知识库导出":
        _render_kb_export(snap)
    if active_folio == "VI  支撑 / 压力":
        _render_price_levels(snap)

    store.close()
