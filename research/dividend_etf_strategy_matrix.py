"""
Strategy x Dividend ETF matrix backtest across 10 real dividend ETFs
(using cached Tushare adjusted price series up to 2026-12-07):

Strategies:
- S0: Buy & Hold (100%)
- S1: Contrarian MA120 +10% trim to 50% / 0% re-enter
- S2: Contrarian MA120 +8% trim to 50% / 0% re-enter
- S3: Core 70% + MA120 grid (-5% -> 100%, +10% -> 40%, 0% -> 70%)
- S4: Positive Trend MA120 (buy >= MA120, sell < MA120)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy
from research.dividend_lowvol_bias_backtest import (
    ContrarianMABiasStrategy,
    CoreContrarianGridStrategy,
    SimpleMATrendStrategy,
    run_backtest,
)

CACHE_DIR = ROOT / "backtesting" / "cache"

ETFS = [
    ("512890.SH", "华泰柏瑞红利低波50"),
    ("515100.SH", "景顺长城红利低波100"),
    ("515300.SH", "嘉实300红利低波"),
    ("515080.SH", "招商中证红利"),
    ("515180.SH", "易方达中证红利"),
    ("510880.SH", "华泰柏瑞上证红利"),
    ("561580.SH", "华泰柏瑞央企红利"),
    ("513630.SH", "摩根港股通低波红利"),
    ("159545.SZ", "易方达恒生港股通高股息低波"),
    ("513530.SH", "华泰柏瑞港股通红利"),
]


def load_cached(symbol: str) -> pd.DataFrame:
    p = CACHE_DIR / f"divbench_{symbol.lower().replace('.', '_')}_ts.csv"
    df = pd.read_csv(p)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.set_index("trade_date").sort_index()


def eval_matrix(df: pd.DataFrame, sym: str) -> dict[str, dict]:
    return {
        "S0死拿": run_backtest(df, BuyAndHoldStrategy(ticker=sym)),
        "S1逆向+10%": run_backtest(df, ContrarianMABiasStrategy(ticker=sym, ma_period=120, upper_bias=0.10)),
        "S2逆向+8%": run_backtest(df, ContrarianMABiasStrategy(ticker=sym, ma_period=120, upper_bias=0.08)),
        "S3网格70%": run_backtest(df, CoreContrarianGridStrategy(ticker=sym, ma_period=120)),
        "S4趋势MA120": run_backtest(df, SimpleMATrendStrategy(ticker=sym, ma_period=120)),
    }


def fmt_cell(m: dict) -> str:
    return f"{m['cagr']*100:+.1f}%({m['max_drawdown']*100:.0f}%/{m['sharpe_ratio']:.2f})"


def build_table(items: list[tuple[str, str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for sym, name, df in items:
        res = eval_matrix(df, sym)
        best_cagr = max(res.items(), key=lambda kv: kv[1]["cagr"])[0]
        best_sharpe = max(res.items(), key=lambda kv: kv[1]["sharpe_ratio"])[0]
        row = {
            "代码": sym,
            "名称": name,
            "S0死拿": fmt_cell(res["S0死拿"]),
            "S1逆向+10%": fmt_cell(res["S1逆向+10%"]),
            "S2逆向+8%": fmt_cell(res["S2逆向+8%"]),
            "S3网格70%": fmt_cell(res["S3网格70%"]),
            "S4趋势MA120": fmt_cell(res["S4趋势MA120"]),
            "最高收益/夏普": f"{best_cagr}/{best_sharpe}",
        }
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    loaded = [(sym, name, load_cached(sym)) for sym, name in ETFS]

    print("\n" + "=" * 132)
    print("[矩阵 A] 各红利 ETF 全周期表现 — 单元格格式: 年化CAGR(最大回撤/夏普)")
    print("=" * 132)
    print(build_table(loaded).to_string(index=False))

    common_start = pd.Timestamp("2021-01-04")
    common_items = [(sym, name, df[df.index >= common_start]) for sym, name, df in loaded if df.index.min() <= common_start]
    print("\n" + "=" * 132)
    print("[矩阵 B] 同区间公平 PK (2021-01-04 ~ 2026-12-07) — 单元格格式: 年化CAGR(最大回撤/夏普)")
    print("=" * 132)
    print(build_table(common_items).to_string(index=False))


if __name__ == "__main__":
    main()
