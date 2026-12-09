"""
Compare Dividend Low-Volatility rule with:
- Top 10 stocks
- Top 15 stocks
- Top 50 stocks (mimicking 512890 index rules)
- Top 15 Quality-enhanced (excluding worst 30% 1y momentum & pe_ttm >= 20)
against 512890.SH ETF (Buy & Hold and MA120 contrarian) on 2017-2026 and 2019-2026.

Rules (annual rebalance at end of Dec, executed at next trading day close):
1. Universe: non-ST, trading, exclude smallest 30% total_mv, 0 < pe_ttm < 50.
2. Dividend continuity: cash_dividend > 0 in each of the past 3 years.
3. Dividend yield: trailing 1y cash dividend / raw_close (capped at 15% to guard against split/special-div outliers).
4. Selection: take top 150 by dividend yield, then sort by lowest 250d realized volatility -> pick Top N, weighted by dividend yield.
"""

from __future__ import annotations

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

DB_PATH = "/Users/xiaoye/Projects/cnequity-lake/data/duckdb/cnequity.duckdb"
ETF_512890_CACHE = Path("/Users/xiaoye/Projects/investing/backtesting/cache/divlow_512890_sh_tickflow_15y.csv")

INIT_CASH = 500_000.0
BUY_COST = 0.0008
SELL_COST = 0.0013


def load_annual_rebalance_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    con = duckdb.connect(DB_PATH, read_only=True)

    # 1. Build year-end signals (last trading day of Dec, or latest available date for end of sample)
    #    and monthly NAV tracking using daily_bars_adj month-ends.
    query = """
    WITH bars AS (
        SELECT
            a.symbol,
            a.trade_date,
            a.close AS adj_close,
            r.close AS raw_close,
            v.pe_ttm,
            v.total_mv,
            COALESCE(ts.risk_warning, FALSE) AS is_st,
            COALESCE(ts.is_trading, TRUE) AS is_trading,
            LN(a.close / NULLIF(LAG(a.close) OVER (PARTITION BY a.symbol ORDER BY a.trade_date), 0)) AS log_ret
        FROM main.daily_bars_adj a
        INNER JOIN main.daily_bars r
            ON a.symbol = r.symbol AND a.trade_date = r.trade_date
        INNER JOIN main.valuation_metrics v
            ON a.symbol = v.symbol AND a.trade_date = v.trade_date
        LEFT JOIN main.trading_status ts
            ON a.symbol = ts.symbol AND a.trade_date = ts.trade_date
        WHERE a.close > 0 AND r.close > 0 AND v.total_mv > 0
    ),
    stats AS (
        SELECT
            symbol,
            trade_date,
            adj_close,
            raw_close,
            pe_ttm,
            total_mv,
            is_st,
            is_trading,
            STDDEV_SAMP(log_ret) OVER (
                PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 249 PRECEDING AND CURRENT ROW
            ) * SQRT(252) AS vol_250d,
            COUNT(log_ret) OVER (
                PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 249 PRECEDING AND CURRENT ROW
            ) AS obs_250d,
            adj_close / NULLIF(LAG(adj_close, 250) OVER (PARTITION BY symbol ORDER BY trade_date), 0) - 1.0 AS ret_250d,
            LEAD(trade_date) OVER (PARTITION BY symbol ORDER BY trade_date) AS next_trade_date,
            LEAD(adj_close) OVER (PARTITION BY symbol ORDER BY trade_date) AS next_adj_close
        FROM bars
    ),
    cal AS (
        SELECT
            trade_date,
            EXTRACT(YEAR FROM trade_date)::INT AS yr,
            EXTRACT(MONTH FROM trade_date)::INT AS mo,
            ROW_NUMBER() OVER (PARTITION BY strftime(trade_date, '%Y-%m') ORDER BY trade_date DESC) AS rn_m
        FROM (SELECT DISTINCT trade_date FROM main.daily_bars_adj)
    ),
    month_ends AS (
        SELECT trade_date AS m_date, yr, mo
        FROM cal
        WHERE rn_m = 1
    ),
    dec_ends AS (
        SELECT m_date AS signal_date, yr
        FROM month_ends
        WHERE mo = 12
    ),
    div_by_yr AS (
        SELECT
            d.signal_date,
            ca.symbol,
            SUM(CASE WHEN ca.ex_date > d.signal_date - INTERVAL 365 DAY AND ca.ex_date <= d.signal_date THEN COALESCE(ca.cash_dividend, 0.0) ELSE 0.0 END) AS div_y1,
            SUM(CASE WHEN ca.ex_date > d.signal_date - INTERVAL 730 DAY AND ca.ex_date <= d.signal_date - INTERVAL 365 DAY THEN COALESCE(ca.cash_dividend, 0.0) ELSE 0.0 END) AS div_y2,
            SUM(CASE WHEN ca.ex_date > d.signal_date - INTERVAL 1095 DAY AND ca.ex_date <= d.signal_date - INTERVAL 730 DAY THEN COALESCE(ca.cash_dividend, 0.0) ELSE 0.0 END) AS div_y3
        FROM dec_ends d
        INNER JOIN main.corporate_actions ca
            ON ca.ex_date > d.signal_date - INTERVAL 1095 DAY
           AND ca.ex_date <= d.signal_date
        WHERE COALESCE(ca.cash_dividend, 0.0) > 0
        GROUP BY d.signal_date, ca.symbol
    )
    SELECT
        s.symbol,
        s.trade_date AS signal_date,
        s.next_trade_date AS exec_date,
        s.adj_close,
        s.next_adj_close,
        s.raw_close,
        s.pe_ttm,
        s.total_mv,
        s.is_st,
        s.is_trading,
        s.vol_250d,
        s.obs_250d,
        s.ret_250d,
        COALESCE(dv.div_y1, 0.0) AS div_y1,
        COALESCE(dv.div_y2, 0.0) AS div_y2,
        COALESCE(dv.div_y3, 0.0) AS div_y3
    FROM stats s
    INNER JOIN dec_ends d ON s.trade_date = d.signal_date
    LEFT JOIN div_by_yr dv ON dv.signal_date = s.trade_date AND dv.symbol = s.symbol
    WHERE s.next_adj_close IS NOT NULL AND s.next_adj_close > 0
    ORDER BY s.trade_date, s.symbol
    """
    dec_panel = con.execute(query).df()
    dec_panel["signal_date"] = pd.to_datetime(dec_panel["signal_date"])

    # Monthly adj prices for smooth monthly drawdown/volatility calculation
    m_query = """
    WITH cal AS (
        SELECT
            trade_date,
            ROW_NUMBER() OVER (PARTITION BY strftime(trade_date, '%Y-%m') ORDER BY trade_date DESC) AS rn_m
        FROM (SELECT DISTINCT trade_date FROM main.daily_bars_adj)
    ),
    month_ends AS (
        SELECT trade_date AS m_date FROM cal WHERE rn_m = 1
    )
    SELECT b.symbol, b.trade_date, b.close AS adj_close
    FROM main.daily_bars_adj b
    INNER JOIN month_ends m ON b.trade_date = m.m_date
    WHERE b.close > 0
    ORDER BY b.trade_date, b.symbol
    """
    m_prices = con.execute(m_query).df()
    m_prices["trade_date"] = pd.to_datetime(m_prices["trade_date"])

    etf_df = pd.read_csv(ETF_512890_CACHE)
    dcol = etf_df.columns[0]
    etf_df[dcol] = pd.to_datetime(etf_df[dcol])
    etf_s = etf_df.set_index(dcol)["512890.SH"].dropna().astype(float).sort_index()

    return dec_panel, m_prices, etf_s


def pick_divlow(
    snap: pd.DataFrame,
    top_n: int,
    quality_filter: bool = False,
) -> pd.DataFrame:
    df = snap.copy()
    df = df[
        (~df["is_st"])
        & (df["is_trading"])
        & (df["pe_ttm"] > 0)
        & (df["pe_ttm"] < 50)
        & (df["obs_250d"] >= 180)
        & (df["vol_250d"] > 0)
        & (df["div_y1"] > 0)
        & (df["div_y2"] > 0)
        & (df["div_y3"] > 0)
    ]
    if len(df) < 60:
        return df.iloc[0:0]

    # Exclude smallest 30% market cap
    mv_cut = df["total_mv"].quantile(0.30)
    df = df[df["total_mv"] > mv_cut]

    # Trailing 1y dividend yield (capped at 15% to filter abnormal data)
    df["dy"] = (df["div_y1"] / df["raw_close"]).clip(upper=0.15)
    df = df[df["dy"] > 0.015]

    if quality_filter:
        df = df[df["pe_ttm"] < 20]
        if df["ret_250d"].notna().sum() > 50:
            mom_cut = df["ret_250d"].quantile(0.30)
            df = df[df["ret_250d"] > mom_cut]

    if len(df) < top_n:
        return df.iloc[0:0]

    # CSI Dividend Low-Vol style: top 150 by dividend yield, then lowest 250d volatility
    pool = df.sort_values("dy", ascending=False).head(150)
    picked = pool.sort_values("vol_250d", ascending=True).head(top_n).copy()
    picked["weight"] = picked["dy"] / picked["dy"].sum()
    return picked


def run_annual_backtest(
    dec_panel: pd.DataFrame,
    m_prices: pd.DataFrame,
    top_n: int,
    quality_filter: bool = False,
    start_rebal_date: str = "2018-12-28",
    end_date: str = "2026-04-10",
) -> dict:
    rebal_dates = sorted(dec_panel["signal_date"].unique())
    rebal_dates = [d for d in rebal_dates if d >= pd.Timestamp(start_rebal_date) and d <= pd.Timestamp(end_date)]

    by_dec = {d: g.set_index("symbol") for d, g in dec_panel.groupby("signal_date")}
    m_pivot = m_prices.pivot(index="trade_date", columns="symbol", values="adj_close").sort_index()

    nav = INIT_CASH
    curr_weights: dict[str, float] = {}
    monthly_navs: dict[pd.Timestamp, float] = {}
    worst_picks: list[dict] = []

    all_months = [d for d in m_pivot.index if d >= rebal_dates[0] and d <= pd.Timestamp(end_date)]
    monthly_navs[all_months[0]] = nav

    # Map each rebalance period
    for idx, d_reb in enumerate(rebal_dates):
        d_next_reb = rebal_dates[idx + 1] if idx + 1 < len(rebal_dates) else pd.Timestamp(end_date)
        snap = by_dec[d_reb]
        picked = pick_divlow(snap, top_n=top_n, quality_filter=quality_filter)
        if picked.empty:
            continue

        target_w = picked["weight"].to_dict()
        all_syms = set(curr_weights.keys()) | set(target_w.keys())
        buy_turn = sum(max(target_w.get(s, 0.0) - curr_weights.get(s, 0.0), 0.0) for s in all_syms)
        sell_turn = sum(max(curr_weights.get(s, 0.0) - target_w.get(s, 0.0), 0.0) for s in all_syms)
        nav *= (1.0 - (buy_turn * BUY_COST + sell_turn * SELL_COST))

        # Track monthly NAVs inside (d_reb, d_next_reb]
        sub_months = [d for d in all_months if d > d_reb and d <= d_next_reb]
        p0_map = {s: float(snap.loc[s, "next_adj_close"]) for s in target_w}
        start_nav = nav

        last_rel_vals = {s: 1.0 for s in target_w}
        for dm in sub_months:
            row_px = m_pivot.loc[dm]
            rel_vals = {}
            for s in target_w:
                px = row_px.get(s, np.nan)
                if pd.notna(px) and px > 0:
                    rel_vals[s] = float(px) / p0_map[s]
                else:
                    rel_vals[s] = last_rel_vals[s]
            port_mult = sum(target_w[s] * rel_vals[s] for s in target_w)
            nav = start_nav * port_mult
            monthly_navs[dm] = nav
            last_rel_vals = rel_vals

        # Record worst performer of the year for diagnostics
        if sub_months:
            yr_rets = {s: last_rel_vals[s] - 1.0 for s in target_w}
            worst_s = min(yr_rets, key=yr_rets.get)
            worst_picks.append({"year": d_reb.year + 1, "symbol": worst_s, "ret": yr_rets[worst_s]})

        # End-of-year drifted weights
        tot = sum(target_w[s] * last_rel_vals[s] for s in target_w)
        curr_weights = {s: (target_w[s] * last_rel_vals[s]) / tot for s in target_w} if tot > 0 else {}

    eq = pd.Series(monthly_navs).sort_index()
    rets = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total_ret = eq.iloc[-1] / eq.iloc[0] - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min())
    ann_vol = float(rets.std() * np.sqrt(12)) if len(rets) > 1 else 0.0
    sharpe = (cagr - 0.02) / ann_vol if ann_vol > 0 else 0.0

    return {
        "eq": eq,
        "final_nav": float(eq.iloc[-1]),
        "total_ret": float(total_ret),
        "cagr": float(cagr),
        "mdd": mdd,
        "ann_vol": ann_vol,
        "sharpe": float(sharpe),
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else 0.0,
        "worst_picks": worst_picks,
    }


def eval_etf(etf_s: pd.Series, start: str, end: str, contrarian: bool = False) -> dict:
    sub = etf_s[etf_s.index <= pd.Timestamp(end)].copy()
    ma120 = sub.rolling(120).mean()
    sub = sub[sub.index >= pd.Timestamp(start)]
    ma120 = ma120.loc[sub.index]

    if not contrarian:
        m_eq = sub.resample("ME").last().dropna()
        m_eq = INIT_CASH * (m_eq / m_eq.iloc[0])
    else:
        weight = 1.0
        state = "full"
        pending_target: float | None = None
        nav = INIT_CASH
        daily_nav: dict[pd.Timestamp, float] = {}
        prev_px = float(sub.iloc[0])
        for dt_idx, px_val in sub.items():
            px = float(px_val)
            nav *= (1.0 + weight * (px / prev_px - 1.0) + (1.0 - weight) * (0.02 / 252.0))
            if pending_target is not None:
                nav *= (1.0 - abs(pending_target - weight) * 0.001)
                weight = pending_target
                pending_target = None
            daily_nav[dt_idx] = nav
            prev_px = px
            ma = ma120.loc[dt_idx]
            if pd.notna(ma) and ma > 0:
                bias = px / float(ma) - 1.0
                if state == "full" and bias >= 0.10:
                    state = "reduced"
                    pending_target = 0.50
                elif state == "reduced" and bias <= 0.0:
                    state = "full"
                    pending_target = 1.0
        m_eq = pd.Series(daily_nav).resample("ME").last().dropna()
        m_eq = INIT_CASH * (m_eq / m_eq.iloc[0])

    rets = m_eq.pct_change().dropna()
    years = (m_eq.index[-1] - m_eq.index[0]).days / 365.25
    total_ret = m_eq.iloc[-1] / m_eq.iloc[0] - 1.0
    cagr = (m_eq.iloc[-1] / m_eq.iloc[0]) ** (1.0 / years) - 1.0
    mdd = float((m_eq / m_eq.cummax() - 1.0).min())
    ann_vol = float(rets.std() * np.sqrt(12))
    sharpe = (cagr - 0.02) / ann_vol
    return {
        "final_nav": float(m_eq.iloc[-1]),
        "total_ret": float(total_ret),
        "cagr": float(cagr),
        "mdd": mdd,
        "ann_vol": ann_vol,
        "sharpe": float(sharpe),
        "calmar": float(cagr / abs(mdd)),
    }


def fmt(rows_list: list[tuple[str, dict]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "策略 (50万初始)": lbl,
                "期末资产": f"{m['final_nav']/10000:.2f}万",
                "累计收益": f"{m['total_ret']*100:+.1f}%",
                "年化CAGR": f"{m['cagr']*100:+.2f}%",
                "最大回撤": f"{m['mdd']*100:.1f}%",
                "年化波动": f"{m['ann_vol']*100:.1f}%",
                "夏普": f"{m['sharpe']:.2f}",
                "卡玛": f"{m['calmar']:.2f}",
            }
            for lbl, m in rows_list
        ]
    )


def main() -> None:
    dec_panel, m_prices, etf_s = load_annual_rebalance_data()

    print("\n" + "=" * 108)
    print("[对比 1] 7年同区间 PK (2019-01 ~ 2026-04): 红利低波规则 Top 10 / 15 / 50 vs 512890 ETF")
    print("=" * 108)
    m_etf_bh = eval_etf(etf_s, "2019-01-18", "2026-04-10", contrarian=False)
    m_etf_ma = eval_etf(etf_s, "2019-01-18", "2026-04-10", contrarian=True)
    m_10 = run_annual_backtest(dec_panel, m_prices, top_n=10, quality_filter=False, start_rebal_date="2018-12-20", end_date="2026-04-10")
    m_15 = run_annual_backtest(dec_panel, m_prices, top_n=15, quality_filter=False, start_rebal_date="2018-12-20", end_date="2026-04-10")
    m_15q = run_annual_backtest(dec_panel, m_prices, top_n=15, quality_filter=True, start_rebal_date="2018-12-20", end_date="2026-04-10")
    m_50 = run_annual_backtest(dec_panel, m_prices, top_n=50, quality_filter=False, start_rebal_date="2018-12-20", end_date="2026-04-10")

    print(
        fmt(
            [
                ("真实基准: 512890 红利低波ETF (死拿)", m_etf_bh),
                ("真实基准: 512890 + MA120乖离+10%减半", m_etf_ma),
                ("红利低波规则模拟 Top 50 (股息率加权)", m_50),
                ("红利低波规则模拟 Top 15 (浓缩版)", m_15),
                ("红利低波规则模拟 Top 10 (极简浓缩)", m_10),
                ("红利低波 Top 15 + 质地动量过滤(踢弱势股)", m_15q),
            ]
        ).to_string(index=False)
    )

    print("\n" + "=" * 108)
    print("[对比 2] 9年更长周期 (2017-01 ~ 2026-10): 含 2018 大熊市")
    print("=" * 108)
    l_10 = run_annual_backtest(dec_panel, m_prices, top_n=10, quality_filter=False, start_rebal_date="2016-12-20", end_date="2026-10-30")
    l_15 = run_annual_backtest(dec_panel, m_prices, top_n=15, quality_filter=False, start_rebal_date="2016-12-20", end_date="2026-10-30")
    l_15q = run_annual_backtest(dec_panel, m_prices, top_n=15, quality_filter=True, start_rebal_date="2016-12-20", end_date="2026-10-30")
    l_50 = run_annual_backtest(dec_panel, m_prices, top_n=50, quality_filter=False, start_rebal_date="2016-12-20", end_date="2026-10-30")
    print(
        fmt(
            [
                ("红利低波规则模拟 Top 50 (股息率加权)", l_50),
                ("红利低波规则模拟 Top 15 (浓缩版)", l_15),
                ("红利低波规则模拟 Top 10 (极简浓缩)", l_10),
                ("红利低波 Top 15 + 质地动量过滤(踢弱势股)", l_15q),
            ]
        ).to_string(index=False)
    )

    print("\n[诊断] Top 15 每年持仓中表现最差单股:")
    print(pd.DataFrame(l_15["worst_picks"]).assign(ret=lambda d: (d["ret"]*100).round(1).astype(str) + "%").to_string(index=False))

    # Print 2025-12 latest Top 15
    latest_dec = dec_panel["signal_date"].max()
    snap_latest = dec_panel[dec_panel["signal_date"] == latest_dec].set_index("symbol")
    p15 = pick_divlow(snap_latest, top_n=15, quality_filter=False)
    print(f"\n[2025-12 调仓] 红利低波规则选出的 Top 15 ({latest_dec.date()}):")
    print(
        pd.DataFrame(
            {
                "代码": p15.index,
                "股息率(%)": (p15["dy"] * 100).round(2).values,
                "PE_TTM": p15["pe_ttm"].round(2).values,
                "250日波动(%)": (p15["vol_250d"] * 100).round(1).values,
                "权重(%)": (p15["weight"] * 100).round(1).values,
            }
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
