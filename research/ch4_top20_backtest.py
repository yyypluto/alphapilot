"""
Backtest CH-4 factor Top 10-20 stock portfolio in A-shares (500k RMB)
using local cnequity.duckdb (2016-01 to 2026-10) and compare against:
- 000922.SH (CSI Dividend price index, 10y)
- 512890.SH (Dividend Low-Vol ETF Buy & Hold, 7y)
- 512890.SH + Contrarian MA120 +10% trim/reenter (7y)

Execution:
- Signal date: last trading day of each month
- Execution date: first trading day of next month (T+1 close), no look-ahead bias
- Realistic A-share friction: buy 8 bps (3 bps comm + 5 bps slip),
  sell 13 bps (3 bps comm + 5 bps stamp duty + 5 bps slip)
- Initial capital: 500,000 RMB
"""

from __future__ import annotations

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

DB_PATH = "/Users/xiaoye/Projects/cnequity-lake/data/duckdb/cnequity.duckdb"
ETF_512890_CACHE = Path("/Users/xiaoye/Projects/investing/backtesting/cache/divlow_512890_sh_tickflow_15y.csv")
IDX_000922_CACHE = Path("/Users/xiaoye/Projects/investing/backtesting/cache/divlow_000922_sh_akshare_20y.csv")

INIT_CASH = 500_000.0
BUY_COST = 0.0008
SELL_COST = 0.0013


def _load_price_series(csv_path: Path, col: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df[col].dropna().astype(float)


def load_monthly_panel() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    con = duckdb.connect(DB_PATH, read_only=True)
    query = """
    WITH base AS (
        SELECT
            b.symbol,
            b.trade_date,
            b.close,
            b.amount,
            v.pe_ttm,
            v.pb,
            v.total_mv,
            v.float_mv,
            COALESCE(ts.risk_warning, FALSE) AS is_st,
            COALESCE(ts.is_trading, TRUE) AS is_trading,
            CASE WHEN v.float_mv > 0 THEN b.amount / v.float_mv ELSE NULL END AS daily_to
        FROM main.daily_bars_adj b
        INNER JOIN main.valuation_metrics v
            ON b.symbol = v.symbol AND b.trade_date = v.trade_date
        LEFT JOIN main.trading_status ts
            ON b.symbol = ts.symbol AND b.trade_date = ts.trade_date
        WHERE b.close > 0
          AND v.total_mv > 0
          AND v.float_mv > 0
    ),
    rolling AS (
        SELECT
            symbol,
            trade_date,
            close,
            pe_ttm,
            pb,
            total_mv,
            float_mv,
            is_st,
            is_trading,
            AVG(daily_to) OVER (
                PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
            ) AS to_20d,
            AVG(daily_to) OVER (
                PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 119 PRECEDING AND CURRENT ROW
            ) AS to_120d,
            COUNT(daily_to) OVER (
                PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 119 PRECEDING AND CURRENT ROW
            ) AS obs_120d,
            LEAD(trade_date) OVER (PARTITION BY symbol ORDER BY trade_date) AS next_trade_date,
            LEAD(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS next_close
        FROM base
    ),
    cal AS (
        SELECT
            trade_date,
            strftime(trade_date, '%Y-%m') AS ym,
            ROW_NUMBER() OVER (PARTITION BY strftime(trade_date, '%Y-%m') ORDER BY trade_date DESC) AS rn_desc
        FROM (SELECT DISTINCT trade_date FROM main.daily_bars_adj)
    ),
    month_ends AS (
        SELECT trade_date AS signal_date, ym
        FROM cal
        WHERE rn_desc = 1
    ),
    div_1y AS (
        SELECT
            m.signal_date,
            ca.symbol,
            SUM(COALESCE(ca.cash_dividend, 0.0)) AS cash_div_1y
        FROM month_ends m
        INNER JOIN main.corporate_actions ca
            ON ca.ex_date > m.signal_date - INTERVAL 365 DAY
           AND ca.ex_date <= m.signal_date
        WHERE COALESCE(ca.cash_dividend, 0.0) > 0
        GROUP BY m.signal_date, ca.symbol
    )
    SELECT
        r.symbol,
        r.trade_date AS signal_date,
        r.next_trade_date AS exec_date,
        r.close AS signal_close,
        r.next_close AS exec_close,
        r.pe_ttm,
        r.pb,
        r.total_mv,
        r.float_mv,
        r.is_st,
        r.is_trading,
        r.to_20d,
        r.to_120d,
        r.obs_120d,
        COALESCE(d.cash_div_1y, 0.0) AS cash_div_1y
    FROM rolling r
    INNER JOIN month_ends m ON r.trade_date = m.signal_date
    LEFT JOIN div_1y d ON d.signal_date = r.trade_date AND d.symbol = r.symbol
    WHERE r.next_close IS NOT NULL AND r.next_close > 0
    ORDER BY r.trade_date, r.symbol
    """
    panel = con.execute(query).df()
    panel["signal_date"] = pd.to_datetime(panel["signal_date"])
    panel["exec_date"] = pd.to_datetime(panel["exec_date"])

    etf_s = _load_price_series(ETF_512890_CACHE, "512890.SH")
    idx_s = _load_price_series(IDX_000922_CACHE, "000922.SH")
    return panel, etf_s, idx_s


def select_portfolio(
    snap: pd.DataFrame,
    top_n: int,
    use_size: bool = True,
    turnover_mode: str = "abnormal",
    require_div: bool = False,
) -> pd.DataFrame:
    df = snap.copy()
    df = df[
        (~df["is_st"])
        & (df["is_trading"])
        & (df["pe_ttm"] > 0)
        & (df["pe_ttm"] < 200)
        & (df["to_20d"] > 0)
        & (df["to_120d"] > 0)
        & (df["obs_120d"] >= 60)
    ]
    if len(df) < max(top_n * 3, 50):
        return df.iloc[0:0]

    mv_cut = df["total_mv"].quantile(0.30)
    df = df[df["total_mv"] > mv_cut]

    if require_div:
        df = df[df["cash_div_1y"] > 0]

    if len(df) < top_n:
        return df.iloc[0:0]

    df["ep"] = 1.0 / df["pe_ttm"]
    r_ep = df["ep"].rank(pct=True)

    if turnover_mode == "abnormal":
        df["abn_to"] = df["to_20d"] / df["to_120d"]
        r_to = (-df["abn_to"]).rank(pct=True)
    else:
        r_to = (-df["to_20d"]).rank(pct=True)

    if use_size:
        r_sz = (-df["total_mv"]).rank(pct=True)
        df["score"] = (r_ep + r_to + r_sz) / 3.0
    else:
        df["score"] = (r_ep + r_to) / 2.0

    return df.sort_values("score", ascending=False).head(top_n)


def _calc_monthly_metrics(eq: pd.Series, turnovers: list[float] | None = None) -> dict:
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
        "avg_monthly_to": float(np.mean(turnovers)) if turnovers else 0.0,
        "start": eq.index[0].date(),
        "end": eq.index[-1].date(),
    }


def run_monthly_backtest(
    panel: pd.DataFrame,
    top_n: int,
    use_size: bool = True,
    turnover_mode: str = "abnormal",
    require_div: bool = False,
    start_date: str = "2016-06-01",
    end_date: str | None = None,
) -> dict:
    dates = sorted(panel["signal_date"].unique())
    dates = [d for d in dates if d >= pd.Timestamp(start_date)]
    if end_date is not None:
        dates = [d for d in dates if d <= pd.Timestamp(end_date)]

    by_date = {d: g.set_index("symbol") for d, g in panel.groupby("signal_date")}

    nav = INIT_CASH
    holdings: dict[str, float] = {}
    equity_curve: list[tuple[pd.Timestamp, float]] = []
    turnovers: list[float] = []

    for i in range(len(dates) - 1):
        d_curr = dates[i]
        d_next = dates[i + 1]
        snap_curr = by_date[d_curr]
        snap_next = by_date[d_next]

        picked = select_portfolio(
            snap_curr,
            top_n=top_n,
            use_size=use_size,
            turnover_mode=turnover_mode,
            require_div=require_div,
        )
        target_syms = picked.index.tolist()
        if not target_syms:
            equity_curve.append((d_next, nav))
            continue

        target_w = {s: 1.0 / len(target_syms) for s in target_syms}

        all_syms = set(holdings.keys()) | set(target_w.keys())
        buy_turn = sum(max(target_w.get(s, 0.0) - holdings.get(s, 0.0), 0.0) for s in all_syms)
        sell_turn = sum(max(holdings.get(s, 0.0) - target_w.get(s, 0.0), 0.0) for s in all_syms)
        cost_rate = buy_turn * BUY_COST + sell_turn * SELL_COST
        nav *= (1.0 - cost_rate)
        turnovers.append((buy_turn + sell_turn) / 2.0)

        port_ret = 0.0
        new_weights: dict[str, float] = {}
        for s, w in target_w.items():
            p0 = float(snap_curr.loc[s, "exec_close"])
            if s in snap_next.index:
                p1 = float(snap_next.loc[s, "exec_close"])
                r = p1 / p0 - 1.0
            else:
                r = -0.20
            port_ret += w * r
            new_weights[s] = w * (1.0 + r)

        nav *= (1.0 + port_ret)
        total_w = sum(new_weights.values())
        holdings = {s: w / total_w for s, w in new_weights.items()} if total_w > 0 else {}
        equity_curve.append((d_next, nav))

    eq = pd.Series({d: v for d, v in equity_curve}).sort_index()
    eq = pd.concat([pd.Series({dates[0]: INIT_CASH}), eq])
    return _calc_monthly_metrics(eq, turnovers)


def eval_series_buy_hold(s: pd.Series, start: str, end: str) -> dict:
    sub = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    m_eq = sub.resample("ME").last().dropna()
    m_eq = INIT_CASH * (m_eq / m_eq.iloc[0])
    return _calc_monthly_metrics(m_eq)


def eval_512890_contrarian_ma120(etf_s: pd.Series, start: str, end: str) -> dict:
    """Daily simulation of 512890 Contrarian MA120 +10% trim to 50% / 0% re-enter, resampled to month-end."""
    sub = etf_s[etf_s.index <= pd.Timestamp(end)].copy()
    ma120 = sub.rolling(120).mean()
    sub = sub[sub.index >= pd.Timestamp(start)]
    ma120 = ma120.loc[sub.index]

    weight = 1.0
    state = "full"
    pending_target: float | None = None
    nav = INIT_CASH
    daily_nav: dict[pd.Timestamp, float] = {}
    prev_px = float(sub.iloc[0])
    daily_cash_ret = 0.02 / 252.0
    trades = 0

    for dt_idx, px_val in sub.items():
        px = float(px_val)
        # Apply daily return on previous weight
        stock_r = px / prev_px - 1.0
        nav *= (1.0 + weight * stock_r + (1.0 - weight) * daily_cash_ret)

        # Execute pending next_close target
        if pending_target is not None:
            delta = abs(pending_target - weight)
            nav *= (1.0 - delta * 0.001)
            weight = pending_target
            pending_target = None
            trades += 1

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
    res = _calc_monthly_metrics(m_eq)
    res["trades"] = trades
    return res


def format_table(rows_data: list[tuple[str, dict]]) -> pd.DataFrame:
    rows = []
    for label, m in rows_data:
        rows.append(
            {
                "策略 (50万初始)": label,
                "期末资产": f"{m['final_nav']/10000:.2f}万",
                "累计收益": f"{m['total_ret']*100:+.1f}%",
                "年化CAGR": f"{m['cagr']*100:+.2f}%",
                "最大回撤": f"{m['mdd']*100:.1f}%",
                "年化波动": f"{m['ann_vol']*100:.1f}%",
                "夏普": f"{m['sharpe']:.2f}",
                "卡玛": f"{m['calmar']:.2f}",
                "月均换手": f"{m['avg_monthly_to']*100:.0f}%",
            }
        )
    return pd.DataFrame(rows)


def annual_returns_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    df_eq = pd.DataFrame(series_map)
    yr_last = df_eq.resample("YE").last()
    # Build year-by-year returns
    years = sorted(yr_last.index.year.unique())
    rows = []
    prev_vals = {k: df_eq[k].dropna().iloc[0] for k in series_map}
    for y in years:
        sub_y = df_eq[df_eq.index.year == y]
        if sub_y.empty:
            continue
        row = {"年份": str(y)}
        for k in series_map:
            s_y = sub_y[k].dropna()
            if s_y.empty:
                row[k] = "-"
                continue
            end_v = float(s_y.iloc[-1])
            start_v = prev_vals[k]
            # If this series just started in this year, use its first value in the year
            first_y = df_eq[k].dropna().index[0].year
            if y == first_y:
                start_v = float(s_y.iloc[0])
            row[k] = f"{(end_v / start_v - 1.0)*100:+.1f}%"
            prev_vals[k] = end_v
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    panel, etf_s, idx_s = load_monthly_panel()

    configs = [
        ("CH-4 原版 Top 10 (去壳+E/P+低异常换手+中小盘)", dict(top_n=10, use_size=True, turnover_mode="abnormal", require_div=False)),
        ("CH-4 原版 Top 20 (去壳+E/P+低异常换手+中小盘)", dict(top_n=20, use_size=True, turnover_mode="abnormal", require_div=False)),
        ("CH-4 低绝对换手 Top 15 (去壳+E/P+低换手+中小盘)", dict(top_n=15, use_size=True, turnover_mode="low_abs", require_div=False)),
        ("CH-4 稳健版 Top 15 (去壳+E/P+低换手, 不押小盘)", dict(top_n=15, use_size=False, turnover_mode="low_abs", require_div=False)),
        ("CH-4 红利防雷版 Top 15 (稳健版+近1年有分红)", dict(top_n=15, use_size=False, turnover_mode="low_abs", require_div=True)),
    ]

    # Part A: 10-year cycle (2016-06 ~ 2026-09)
    print("\n" + "=" * 116)
    print("[对比 A] 10年完整牛熊周期: 2016-06 ~ 2026-09 (50万初始, 含2018熊市/2019-2020成长牛/2021-2026红利周期)")
    print("=" * 116)
    res_10y: list[tuple[str, dict]] = [
        ("基准: 000922 中证红利(价格指数,不含息)", eval_series_buy_hold(idx_s, "2016-06-01", "2026-04-14")),
    ]
    res_10y_dict: dict[str, dict] = {}
    for label, kw in configs:
        m = run_monthly_backtest(panel, start_date="2016-06-01", end_date=None, **kw)
        res_10y.append((label, m))
        res_10y_dict[label] = m
    print(format_table(res_10y).to_string(index=False))

    # Part B: 7-year direct PK vs 512890 (2019-02 ~ 2026-03)
    print("\n" + "=" * 116)
    print("[对比 B] 7年同区间直接PK: 2019-02 ~ 2026-03 (包含2019-2020成长大牛市 + 2021-2026红利周期)")
    print("=" * 116)
    m_etf_bh = eval_series_buy_hold(etf_s, "2019-02-01", "2026-04-10")
    m_etf_ma = eval_512890_contrarian_ma120(etf_s, "2019-02-01", "2026-04-10")
    res_7y: list[tuple[str, dict]] = [
        ("基准1: 512890 红利低波ETF (全程死拿)", m_etf_bh),
        (f"基准2: 512890 + MA120乖离+10%减半 (交易{m_etf_ma['trades']}次)", m_etf_ma),
    ]
    for label, kw in configs:
        m = run_monthly_backtest(panel, start_date="2019-02-01", end_date="2026-04-10", **kw)
        res_7y.append((label, m))
    print(format_table(res_7y).to_string(index=False))

    # Part C: Annual returns breakdown (2016-2026)
    print("\n" + "=" * 116)
    print("[对比 C] 2016-2026 逐年收益率拆解")
    print("=" * 116)
    yr_df = annual_returns_table(
        {
            "512890死拿": m_etf_bh["eq"],
            "512890乖离波段": m_etf_ma["eq"],
            "CH4原版Top10": res_10y_dict["CH-4 原版 Top 10 (去壳+E/P+低异常换手+中小盘)"]["eq"],
            "CH4稳健Top15": res_10y_dict["CH-4 稳健版 Top 15 (去壳+E/P+低换手, 不押小盘)"]["eq"],
            "CH4红利防雷Top15": res_10y_dict["CH-4 红利防雷版 Top 15 (稳健版+近1年有分红)"]["eq"],
        }
    )
    print(yr_df.to_string(index=False))

    # Part D: Latest portfolio snapshot
    latest_date = panel["signal_date"].max()
    latest_snap = panel[panel["signal_date"] == latest_date].set_index("symbol")
    picked_latest = select_portfolio(
        latest_snap, top_n=15, use_size=False, turnover_mode="low_abs", require_div=True
    )
    print("\n" + "=" * 116)
    print(f"[最新选股参考] {latest_date.date()} CH-4 红利防雷版 Top 15 名单:")
    print("=" * 116)
    out_latest = pd.DataFrame(
        {
            "代码": picked_latest.index,
            "PE_TTM": picked_latest["pe_ttm"].round(2).values,
            "EP(%)": (100.0 / picked_latest["pe_ttm"]).round(2).values,
            "总市值(亿)": (picked_latest["total_mv"] / 1e8).round(1).values,
            "20日均换手(%)": (picked_latest["to_20d"] * 100).round(2).values,
            "近1年每股分红": picked_latest["cash_div_1y"].round(3).values,
        }
    )
    print(out_latest.to_string(index=False))


if __name__ == "__main__":
    main()
