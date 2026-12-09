"""
Long-horizon dividend index & ETF strategy backtest (2006–2026 & 2016–2026).

Reuses the 5 strategies from `research/dividend_etf_strategy_matrix.py`:
- S0: Buy & Hold (100%)
- S1: Contrarian MA120 +10% trim to 50% / 0% re-enter
- S2: Contrarian MA120 +8% trim to 50% / 0% re-enter
- S3: Core 70% + MA120 grid (-5% -> 100%, +10% -> 40%, 0% -> 70%)
- S4: Positive Trend MA120 (buy >= MA120, sell < MA120)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.dividend_etf_strategy_matrix import (
    CACHE_DIR,
    build_table,
    eval_matrix,
    fmt_cell,
    load_cached,
)

TUSHARE_URL = "http://api.tushare.pro"
TUSHARE_TOKEN = os.environ.get(
    "TUSHARE_TOKEN",
    "c32cc774ab5d59981bb5661526d68a455ce0e771ddbafdd4f2319574",
)
DATE_WINDOWS = [
    ("20050101", "20121231"),
    ("20130101", "20191231"),
    ("20200101", "20261231"),
]

# (ts_code, display_name, fallback_code_if_empty)
INDEX_SPECS: list[tuple[str, str, str | None]] = [
    ("H20269.CSI", "红利低波全收益(512890标的)", None),
    ("H20955.CSI", "红利低波100全收益(515100标的)", None),
    ("H20740.CSI", "300红利低波全收益(515300标的)", None),
    ("H00922.CSI", "中证红利全收益(515080标的)", None),
    ("H00015.CSI", "上证红利全收益(510880标的)", "000015.SH"),
    ("930914.CSI", "港股通高股息(价格,2014-11起)", None),
]

REGIMES = [
    ("2006-01-04 ~ 2010-12-31 (07疯牛/08股灾/09反弹)", "2006-01-04", "2010-12-31"),
    ("2011-01-04 ~ 2015-12-31 (熊市/15杠杆牛股灾)", "2011-01-04", "2015-12-31"),
    ("2016-01-04 ~ 2020-12-31 (18熊市/成长压制期)", "2016-01-04", "2020-12-31"),
    ("2021-01-04 ~ 2026-12-04 (红利大牛市)", "2021-01-04", "2026-12-04"),
]


def fetch_index_daily(ts_code: str) -> pd.DataFrame:
    cache_path = CACHE_DIR / f"dividx_{ts_code.lower().replace('.', '_')}_ts.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        rows: list[list] = []
        cols: list[str] = []
        for start_d, end_d in DATE_WINDOWS:
            resp = requests.post(
                TUSHARE_URL,
                json={
                    "api_name": "index_daily",
                    "token": TUSHARE_TOKEN,
                    "params": {
                        "ts_code": ts_code,
                        "start_date": start_d,
                        "end_date": end_d,
                    },
                    "fields": "ts_code,trade_date,open,high,low,close,vol",
                },
                timeout=30,
            ).json()
            data = resp.get("data") or {}
            items = data.get("items") or []
            if items:
                cols = data["fields"]
                rows.extend(items)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=cols)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)

    df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str))
    df = df.set_index("trade_date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    out = pd.DataFrame({ts_code: close, "VIX": 20.0, "RFR": 0.045}, index=close.index)
    return out


def load_all_series() -> list[tuple[str, str, pd.DataFrame]]:
    loaded: list[tuple[str, str, pd.DataFrame]] = []
    for code, name, fallback in INDEX_SPECS:
        df = fetch_index_daily(code)
        actual_code, actual_name = code, name
        if df.empty and fallback:
            print(f"[WARN] {code} ({name}) 无 index_daily 数据，回退到价格指数 {fallback}")
            df = fetch_index_daily(fallback)
            actual_code = fallback
            actual_name = name.replace("全收益", "(价格指数)")
        if df.empty:
            print(f"[WARN] {code} ({name}) 返回空数据，已跳过")
            continue
        loaded.append((actual_code, actual_name, df))

    # Include real adjusted ETF 510880.SH (2010–2026)
    etf_510880 = load_cached("510880.SH")
    loaded.append(("510880.SH", "华泰柏瑞上证红利ETF(真实复权)", etf_510880))
    return loaded


def print_full_table(items: list[tuple[str, str, pd.DataFrame]]) -> None:
    rows = []
    for sym, name, df in items:
        res = eval_matrix(df, sym)
        best_cagr = max(res.items(), key=lambda kv: kv[1]["cagr"])[0]
        best_sharpe = max(res.items(), key=lambda kv: kv[1]["sharpe_ratio"])[0]
        rows.append(
            {
                "代码": sym,
                "名称": name,
                "区间": f"{df.index.min().strftime('%Y-%m-%d')}~{df.index.max().strftime('%Y-%m-%d')}",
                "S0死拿": fmt_cell(res["S0死拿"]),
                "S1逆向+10%": fmt_cell(res["S1逆向+10%"]),
                "S2逆向+8%": fmt_cell(res["S2逆向+8%"]),
                "S3网格70%": fmt_cell(res["S3网格70%"]),
                "S4趋势MA120": fmt_cell(res["S4趋势MA120"]),
                "最高收益/夏普": f"{best_cagr}/{best_sharpe}",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def print_regime_table(sym: str, name: str, df: pd.DataFrame) -> None:
    rows = []
    for label, start_s, end_s in REGIMES:
        sub = df[(df.index >= pd.Timestamp(start_s)) & (df.index <= pd.Timestamp(end_s))]
        if len(sub) < 130:
            continue
        res = eval_matrix(sub, sym)
        best_cagr = max(res.items(), key=lambda kv: kv[1]["cagr"])[0]
        best_sharpe = max(res.items(), key=lambda kv: kv[1]["sharpe_ratio"])[0]
        rows.append(
            {
                "周期阶段": label,
                "S0死拿": fmt_cell(res["S0死拿"]),
                "S1逆向+10%": fmt_cell(res["S1逆向+10%"]),
                "S2逆向+8%": fmt_cell(res["S2逆向+8%"]),
                "S3网格70%": fmt_cell(res["S3网格70%"]),
                "S4趋势MA120": fmt_cell(res["S4趋势MA120"]),
                "最高收益/夏普": f"{best_cagr}/{best_sharpe}",
            }
        )
    print(f"\n--- {sym} {name} 分阶段牛熊周期检验 ---")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    loaded = load_all_series()
    print("\n=== 数据加载校验 ===")
    for sym, name, df in loaded:
        nans = int(df[sym].isna().sum())
        print(
            f"{sym:11s} | {name:24s} | rows={len(df):4d} | "
            f"{df.index.min().strftime('%Y-%m-%d')} ~ {df.index.max().strftime('%Y-%m-%d')} | NaNs={nans}"
        )

    # Table 1: 2016-01-04 ~ 2026-12-04 (11年)
    start_2016 = pd.Timestamp("2016-01-04")
    end_2026 = pd.Timestamp("2026-12-04")
    items_2016 = [
        (sym, name, df[(df.index >= start_2016) & (df.index <= end_2026)])
        for sym, name, df in loaded
        if df.index.min() <= pd.Timestamp("2016-01-10")
    ]
    print("\n" + "=" * 140)
    print("[表 1] 11年统一回测 (2016-01-04 ~ 2026-12-04) — 单元格格式: 年化CAGR(最大回撤/夏普)")
    print("=" * 140)
    print(build_table(items_2016).to_string(index=False))

    # Table 2: Full history (2006-01-04 ~ 2026-12-04, 21年; 510880 2010~2026; 930914 2014~2026)
    items_full = [
        (sym, name, df[df.index >= pd.Timestamp("2006-01-04")])
        for sym, name, df in loaded
    ]
    print("\n" + "=" * 148)
    print("[表 2] 全周期长历史回测 (2006-01-04 起至 2026-12-04/07) — 单元格格式: 年化CAGR(最大回撤/夏普)")
    print("=" * 148)
    print_full_table(items_full)

    # Table 3: 4 Regimes on H20269.CSI & H00922.CSI
    print("\n" + "=" * 148)
    print("[表 3] 分阶段牛熊周期检验 (2006–2026 拆为 4 段)")
    print("=" * 148)
    by_code = {sym: (name, df) for sym, name, df in loaded}
    for target in ["H20269.CSI", "H00922.CSI"]:
        if target in by_code:
            t_name, t_df = by_code[target]
            print_regime_table(target, t_name, t_df)


if __name__ == "__main__":
    main()
