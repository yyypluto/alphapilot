"""
Full benchmark of mainstream Dividend / Dividend Low-Vol ETFs across:
- A-share Dividend Low-Vol (50 / 100 / 300)
- A-share Broad Dividend (CSI Dividend / SSE Dividend / SZSE Dividend / SOE Dividend)
- HK Connect High Dividend / Low-Vol

Compares Buy & Hold vs Contrarian MA120 (+10% trim to 50%, 0% re-enter)
across:
1. Full available history (up to 15 years)
2. Fair common window (2021-01-04 to latest)
3. Latest MA120 bias health check
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy
from research.dividend_lowvol_bias_backtest import ContrarianMABiasStrategy, run_backtest

TUSHARE_TOKEN = "c32cc774ab5d59981bb5661526d68a455ce0e771ddbafdd4f2319574"
CACHE_DIR = ROOT / "backtesting" / "cache"

UNIVERSE = [
    ("512890.SH", "华泰柏瑞红利低波50", "A股红利低波"),
    ("515100.SH", "景顺长城红利低波100", "A股红利低波"),
    ("515300.SH", "嘉实300红利低波", "A股红利低波"),
    ("515180.SH", "易方达中证红利", "A股纯红利"),
    ("515080.SH", "招商中证红利", "A股纯红利"),
    ("510880.SH", "华泰柏瑞上证红利", "A股纯红利"),
    ("159905.SZ", "工银深证红利", "A股纯红利"),
    ("561580.SH", "华泰柏瑞央企红利", "央企红利"),
    ("513630.SH", "摩根港股通低波红利", "港股高股息"),
    ("159545.SZ", "易方达恒生港股通高股息低波", "港股高股息"),
    ("513530.SH", "华泰柏瑞港股通红利", "港股高股息"),
]


def _safe_cache_name(symbol: str) -> str:
    return f"divbench_{symbol.lower().replace('.', '_')}"


def _ts_query(api_name: str, params: dict[str, str]) -> pd.DataFrame:
    resp = requests.post(
        "http://api.tushare.pro",
        json={"api_name": api_name, "token": TUSHARE_TOKEN, "params": params},
        timeout=20,
    )
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"Tushare {api_name} error: {payload.get('msg')}")
    data = payload.get("data", {})
    return pd.DataFrame(data.get("items", []), columns=data.get("fields", []))


def load_etf_data(symbol: str) -> pd.DataFrame | None:
    cache_path = CACHE_DIR / f"{_safe_cache_name(symbol)}_ts.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        return df.set_index("trade_date").sort_index()

    try:
        windows = [("20100101", "20181231"), ("20190101", "20261231")]
        daily_parts = []
        adj_parts = []
        for s_dt, e_dt in windows:
            d_part = _ts_query("fund_daily", {"ts_code": symbol, "start_date": s_dt, "end_date": e_dt})
            a_part = _ts_query("fund_adj", {"ts_code": symbol, "start_date": s_dt, "end_date": e_dt})
            if not d_part.empty:
                daily_parts.append(d_part)
            if not a_part.empty:
                adj_parts.append(a_part)
            time.sleep(0.15)

        if not daily_parts or not adj_parts:
            return None

        daily = pd.concat(daily_parts, ignore_index=True).drop_duplicates(subset=["trade_date"])
        adj = pd.concat(adj_parts, ignore_index=True).drop_duplicates(subset=["trade_date"])
        merged = daily[["trade_date", "close"]].merge(adj[["trade_date", "adj_factor"]], on="trade_date", how="inner")
        merged["trade_date"] = pd.to_datetime(merged["trade_date"], format="%Y%m%d")
        merged[symbol] = merged["close"].astype(float) * merged["adj_factor"].astype(float)
        merged["VIX"] = 20.0
        merged["RFR"] = 0.045
        out = merged[["trade_date", symbol, "VIX", "RFR"]].sort_values("trade_date").dropna()
        out.to_csv(cache_path, index=False)
        return out.set_index("trade_date")
    except Exception as exc:
        print(f"[Warn] Failed to load {symbol}: {exc}")
        return None


def eval_pair(df: pd.DataFrame, symbol: str) -> tuple[dict[str, Any], dict[str, Any]]:
    m_bh = run_backtest(df, BuyAndHoldStrategy(ticker=symbol))
    m_ct = run_backtest(df, ContrarianMABiasStrategy(ticker=symbol, ma_period=120, upper_bias=0.10))
    return m_bh, m_ct


def main() -> None:
    loaded: list[tuple[str, str, str, pd.DataFrame]] = []
    for sym, name, grp in UNIVERSE:
        df = load_etf_data(sym)
        if df is not None:
            loaded.append((sym, name, grp, df))

    if not loaded:
        print("No ETF data loaded.")
        return

    # Table 1: Full available history
    print("\n" + "=" * 124)
    print("[表 1] 全市场主流红利 ETF 成立以来全周期对比 (次日收盘成交, 0.1%费率, 闲置现金2%)")
    print("=" * 124)
    rows1 = []
    for sym, name, grp, df in loaded:
        m_bh, m_ct = eval_pair(df, sym)
        rows1.append(
            {
                "代码": sym,
                "名称": name,
                "类别": grp,
                "区间": f"{df.index.min().date()}~{df.index.max().date()}",
                "死拿CAGR": f"{m_bh['cagr']*100:+.2f}%",
                "死拿回撤": f"{m_bh['max_drawdown']*100:.1f}%",
                "死拿夏普": f"{m_bh['sharpe_ratio']:.2f}",
                "MA120波段CAGR": f"{m_ct['cagr']*100:+.2f}%",
                "波段回撤": f"{m_ct['max_drawdown']*100:.1f}%",
                "波段夏普": f"{m_ct['sharpe_ratio']:.2f}",
                "波段超额": f"{(m_ct['cagr']-m_bh['cagr'])*100:+.2f}%",
                "交易": m_ct["trades"],
            }
        )
    print(pd.DataFrame(rows1).to_string(index=False))

    # Table 2: Fair common window 2021-01-04 ~ latest
    common_start = pd.Timestamp("2021-01-04")
    common_end = min(df.index.max() for _, _, _, df in loaded if df.index.min() <= common_start)
    print("\n" + "=" * 124)
    print(f"[表 2] 同区间公平 PK ({common_start.date()} ~ {common_end.date()}) — 仅纳入 2021 年前已上市 ETF，按死拿夏普排序")
    print("=" * 124)
    rows2 = []
    for sym, name, grp, df in loaded:
        if df.index.min() > common_start:
            continue
        sub = df[(df.index >= common_start) & (df.index <= common_end)]
        m_bh, m_ct = eval_pair(sub, sym)
        rows2.append(
            {
                "_sharpe": m_bh["sharpe_ratio"],
                "代码": sym,
                "名称": name,
                "类别": grp,
                "死拿累计": f"{m_bh['total_return']*100:+.1f}%",
                "死拿CAGR": f"{m_bh['cagr']*100:+.2f}%",
                "死拿回撤": f"{m_bh['max_drawdown']*100:.1f}%",
                "死拿波动": f"{m_bh['ann_vol']*100:.1f}%",
                "死拿夏普": f"{m_bh['sharpe_ratio']:.2f}",
                "MA120波段CAGR": f"{m_ct['cagr']*100:+.2f}%",
                "波段夏普": f"{m_ct['sharpe_ratio']:.2f}",
                "波段超额": f"{(m_ct['cagr']-m_bh['cagr'])*100:+.2f}%",
            }
        )
    df2 = pd.DataFrame(rows2).sort_values("_sharpe", ascending=False).drop(columns=["_sharpe"])
    print(df2.to_string(index=False))

    # Table 3: Latest MA120 bias health check
    print("\n" + "=" * 124)
    print("[表 3] 最新 MA120 乖离率体检表")
    print("=" * 124)
    rows3 = []
    for sym, name, grp, df in loaded:
        s = df[sym].dropna()
        ma120 = float(s.iloc[-120:].mean())
        px = float(s.iloc[-1])
        bias = (px / ma120 - 1.0) * 100.0
        if bias >= 10.0:
            zone = "过热减仓区(>=+10%)"
        elif bias >= 8.0:
            zone = "警戒区(+8%~+10%)"
        elif bias <= 0.0:
            zone = "低吸/接回区(<=MA120)"
        else:
            zone = "正常持有区(0%~+8%)"
        rows3.append(
            {
                "代码": sym,
                "名称": name,
                "最新日期": str(s.index.max().date()),
                "最新复权价": f"{px:.4f}",
                "MA120": f"{ma120:.4f}",
                "当前乖离率": f"{bias:+.2f}%",
                "状态提示": zone,
            }
        )
    print(pd.DataFrame(rows3).to_string(index=False))


if __name__ == "__main__":
    main()
