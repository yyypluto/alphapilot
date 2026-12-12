#!/usr/bin/env python3
"""Apples-to-apples comparison: MF_V2_Strict + 512890.SH (MA120 +10% bias) vs individual Dividend_LowVol."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INVESTING_ROOT = Path(__file__).resolve().parents[1]
LIANGHUA_ROOT = Path("/Users/xiaoye/Projects/lianghua")
QALAB_TARGETS_DIR = Path(
    "/Users/xiaoye/Projects/test_python/quant_agent_lab/runs/ashare/holdout_multiregime_2011_2026/targets"
)
CACHE_DIR = INVESTING_ROOT / "backtesting" / "cache"
OUT_PATH = INVESTING_ROOT / "runs" / "mf_plus_512890_bias_summary.json"

if str(LIANGHUA_ROOT) not in sys.path:
    sys.path.insert(0, str(LIANGHUA_ROOT))


def load_512890_series() -> pd.Series:
    df = pd.read_csv(CACHE_DIR / "divbench_512890_sh_ts.csv")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["512890.SH"]).sort_values("trade_date").drop_duplicates("trade_date")
    return pd.Series(df["512890.SH"].astype(float).values, index=df["trade_date"].values, name="512890.SH")


def load_h20269_series() -> pd.Series:
    df = pd.read_csv(CACHE_DIR / "dividx_h20269_csi_ts.csv")
    df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str)).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["close"]).sort_values("trade_date").drop_duplicates("trade_date")
    return pd.Series(df["close"].astype(float).values, index=df["trade_date"].values, name="H20269.CSI")


def sim_contrarian_ma120(
    prices: pd.Series,
    start: str,
    end: str,
    *,
    ma_period: int = 120,
    upper_bias: float = 0.10,
    reentry_bias: float = 0.0,
    reduced_weight: float = 0.50,
    fee_rate: float = 0.00005,  # 基金万 0.5 免 5
    slippage_bps: float = 5.0,
    cash_yield_annual: float = 0.0,
    buy_and_hold: bool = False,
) -> tuple[pd.Series, int]:
    """Strictly T+1 daily simulation of Contrarian MA120 (+10% trim to 50%, 0% re-enter)."""
    s = prices.sort_index()
    s = s[s.index <= end]
    ma = s.rolling(ma_period, min_periods=ma_period).mean()
    dates = list(s.index)
    vals = s.to_numpy(dtype=float)
    ma_vals = ma.to_numpy(dtype=float)

    eq = 1.0
    cur_w = 0.0
    pending_w = 1.0  # enter at start day open/close transition
    state = "full"
    trades = 0
    started = False
    out_dates: list[str] = []
    out_eq: list[float] = []
    cost_rate = fee_rate + slippage_bps / 10_000.0

    for idx, d in enumerate(dates):
        if d < start:
            # Warm up state only if already inside or keep init until start
            continue
        if not started:
            started = True
            cur_w = 1.0
            eq = 1.0 - cost_rate  # initial entry cost
            trades += 1
            out_dates.append(d)
            out_eq.append(eq)
            if not buy_and_hold and np.isfinite(ma_vals[idx]):
                bias = vals[idx] / ma_vals[idx] - 1.0
                if bias >= upper_bias:
                    state = "reduced"
                    pending_w = reduced_weight
                else:
                    pending_w = 1.0
            else:
                pending_w = 1.0
            continue

        # Apply return from idx-1 -> idx using weight held into today (cur_w = pending_w from yesterday close)
        ret = vals[idx] / vals[idx - 1] - 1.0
        # Rebalance at today's price transition (T+1 after yesterday's close signal)
        if abs(pending_w - cur_w) > 1e-12:
            trades += 1
            eq *= 1.0 - abs(pending_w - cur_w) * cost_rate
            cur_w = pending_w
        eq *= 1.0 + cur_w * ret + (1.0 - cur_w) * (cash_yield_annual / 252.0)
        out_dates.append(d)
        out_eq.append(eq)

        if buy_and_hold or not np.isfinite(ma_vals[idx]):
            pending_w = 1.0
        else:
            bias = vals[idx] / ma_vals[idx] - 1.0
            if state == "full" and bias >= upper_bias:
                state = "reduced"
                pending_w = reduced_weight
            elif state == "reduced" and bias <= reentry_bias:
                state = "full"
                pending_w = 1.0
            else:
                pending_w = cur_w

    return pd.Series(out_eq, index=out_dates), trades


def sim_sleeve_blend(
    eq_a: pd.Series,
    eq_b: pd.Series,
    w_a: float,
    w_b: float,
    *,
    rebal_cost_bps: float = 10.0,
) -> pd.Series:
    """Quarterly-rebalanced sleeve blend on common trading dates."""
    common = eq_a.index.intersection(eq_b.index)
    a = eq_a.loc[common].astype(float)
    b = eq_b.loc[common].astype(float)
    ra = a.pct_change().fillna(0.0).to_numpy()
    rb = b.pct_change().fillna(0.0).to_numpy()
    dates = list(common)

    val_a = w_a
    val_b = w_b
    out = [val_a + val_b]
    cost = rebal_cost_bps / 10_000.0

    for i in range(1, len(dates)):
        val_a *= 1.0 + ra[i]
        val_b *= 1.0 + rb[i]
        total = val_a + val_b
        # Rebalance at quarter boundary (when quarter changes at next bar)
        cur_q = (dates[i][:4], (int(dates[i][5:7]) - 1) // 3)
        prev_q = (dates[i - 1][:4], (int(dates[i - 1][5:7]) - 1) // 3)
        if cur_q != prev_q and total > 0:
            target_a = total * w_a
            turnover = abs(target_a - val_a)
            total -= turnover * cost
            val_a = total * w_a
            val_b = total * w_b
        out.append(total)

    return pd.Series(out, index=common)


def metrics_from_curve(eq: pd.Series, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    s = eq
    if start:
        s = s[s.index >= start]
    if end:
        s = s[s.index <= end]
    s = s / float(s.iloc[0])
    rets = s.pct_change().dropna()
    days = (pd.Timestamp(s.index[-1]) - pd.Timestamp(s.index[0])).days
    years = days / 365.25 if days > 0 else 0.0
    final = float(s.iloc[-1])
    cagr = final ** (1.0 / years) - 1.0 if years > 0 and final > 0 else 0.0
    mdd = float((s / s.cummax() - 1.0).min())
    sd = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float(rets.mean()) / sd * math.sqrt(252.0) if sd > 0 else 0.0
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {
        "cagr_cal%": round(cagr * 100.0, 2),
        "total_ret%": round((final - 1.0) * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd%": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
    }


def calendar_returns(eq: pd.Series) -> dict[str, float]:
    year_last: dict[str, float] = {}
    for d, v in eq.items():
        year_last[str(d)[:4]] = float(v)
    out: dict[str, float] = {}
    prev = float(eq.iloc[0])
    for yr in sorted(year_last):
        cur = year_last[yr]
        out[yr] = round((cur / prev - 1.0) * 100.0, 2)
        prev = cur
    return out


def main() -> int:
    import qalab_replay as qr

    # Authorized in-memory override only; on-disk files remain sealed.
    qr.HOLDOUT_START = "2026-07-28"

    rec_map = {
        sid: qr.load_targets(QALAB_TARGETS_DIR / f"{sid}.json")
        for sid in ("MF_V2_Strict", "Dividend_LowVol_Strict_Buf100", "Blend_60MF_Strict_40Div_Buf100")
    }
    all_syms = sorted({sym for recs in rec_map.values() for r in recs for sym in r.weights})
    market = qr._load_qalab_three_view_market(qr.DEFAULT_CATALOG, all_syms, start="2010-12-01", fill="open")
    if market is None:
        raise RuntimeError("Failed to load three-view market")
    market.dividends, market.has_dividend_table = qr._load_qalab_dividends(qr.DEFAULT_CATALOG, all_syms)
    market.adj_factor_artifact_dates = qr._load_adj_factor_artifact_dates(qr.DEFAULT_CATALOG)
    market.index_dividends()

    curves: dict[str, pd.Series] = {}
    for sid, recs in rec_map.items():
        res = qr.replay_targets(
            recs,
            market,
            capital=2_000_000.0,
            slippage_bps=5.0,
            delist_haircut=0.5,
            stop_loss_pct=None,
            dividend_mode="exact",
            max_participation=0.05,
            commission_rate=0.00008,
            min_commission=0.0,
            strategy_id=sid,
            start="2011-01-01",
            end="2026-07-27",
        )
        assert res.metrics["max_invariant_error"] < 1e-9
        curves[sid] = pd.Series(
            [eq for _, eq in res.equity_curve],
            index=[d for d, _ in res.equity_curve],
            dtype=float,
        )

    etf_512890 = load_512890_series()
    idx_h20269 = load_h20269_series()

    # Table 1: Real 512890.SH ETF overlap (2019-02-01 .. 2026-07-27) + Holdout (2025-01-01 .. 2026-07-27)
    etf_start, etf_end = "2019-02-01", "2026-07-27"
    eq_512890_bh, _ = sim_contrarian_ma120(etf_512890, etf_start, etf_end, buy_and_hold=True)
    eq_512890_ma10, t_ma10 = sim_contrarian_ma120(etf_512890, etf_start, etf_end, upper_bias=0.10)
    eq_512890_ma8_0, t_ma8 = sim_contrarian_ma120(etf_512890, etf_start, etf_end, upper_bias=0.08, cash_yield_annual=0.0)
    eq_512890_ma8_2, _ = sim_contrarian_ma120(etf_512890, etf_start, etf_end, upper_bias=0.08, cash_yield_annual=0.02)

    t1_curves = {
        "MF_V2_Strict": curves["MF_V2_Strict"][curves["MF_V2_Strict"].index >= etf_start],
        "Dividend_LowVol_Strict_Buf100": curves["Dividend_LowVol_Strict_Buf100"][
            curves["Dividend_LowVol_Strict_Buf100"].index >= etf_start
        ],
        "512890_BuyHold": eq_512890_bh,
        f"512890_MA120_Bias10 (trades={t_ma10})": eq_512890_ma10,
        f"512890_MA120_Bias8 (0%cash,t={t_ma8})": eq_512890_ma8_0,
        f"512890_MA120_Bias8 (2%cash,t={t_ma8})": eq_512890_ma8_2,
        "Blend_60MF_40DivStock": curves["Blend_60MF_Strict_40Div_Buf100"][
            curves["Blend_60MF_Strict_40Div_Buf100"].index >= etf_start
        ],
        "Blend_60MF_40_512890_BH": sim_sleeve_blend(curves["MF_V2_Strict"], eq_512890_bh, 0.60, 0.40),
        "Blend_60MF_40_512890_Bias10": sim_sleeve_blend(curves["MF_V2_Strict"], eq_512890_ma10, 0.60, 0.40),
        "Blend_60MF_40_512890_Bias8 (2%cash)": sim_sleeve_blend(curves["MF_V2_Strict"], eq_512890_ma8_2, 0.60, 0.40),
    }

    rows_etf = []
    for name, c in t1_curves.items():
        m_full = metrics_from_curve(c, etf_start, etf_end)
        m_hold = metrics_from_curve(c, "2025-01-01", etf_end)
        rows_etf.append(
            {
                "strategy": name,
                "7.5y_cagr%": m_full["cagr_cal%"],
                "7.5y_sharpe": m_full["sharpe"],
                "7.5y_mdd%": m_full["max_dd%"],
                "7.5y_calmar": m_full["calmar"],
                "holdout_cagr%": m_hold["cagr_cal%"],
                "holdout_sharpe": m_hold["sharpe"],
                "holdout_mdd%": m_hold["max_dd%"],
            }
        )
    print("\n=== Table 1: Real 512890.SH ETF PK (2019-02-01..2026-07-27) & Holdout (2025-01-01..2026-07-27) ===")
    print(pd.DataFrame(rows_etf).to_string(index=False))

    # Table 2A: 2016-01-01 .. 2026-07-27 (10.6y, aligned with 8da34175)
    h16_start = "2016-01-01"
    h16_end = min("2026-07-27", str(idx_h20269.index.max()))
    eq_h16_bh, _ = sim_contrarian_ma120(idx_h20269, h16_start, h16_end, buy_and_hold=True)
    eq_h16_10, t_h16_10 = sim_contrarian_ma120(idx_h20269, h16_start, h16_end, upper_bias=0.10, cash_yield_annual=0.02)
    eq_h16_8, t_h16_8 = sim_contrarian_ma120(idx_h20269, h16_start, h16_end, upper_bias=0.08, cash_yield_annual=0.02)
    t2a_curves = {
        "MF_V2_Strict": curves["MF_V2_Strict"],
        "Dividend_LowVol_Strict_Buf100": curves["Dividend_LowVol_Strict_Buf100"],
        "H20269_BuyHold": eq_h16_bh,
        f"H20269_MA120_Bias10 (2%cash,t={t_h16_10})": eq_h16_10,
        f"H20269_MA120_Bias8 (2%cash,t={t_h16_8})": eq_h16_8,
        "Blend_60MF_40DivStock": curves["Blend_60MF_Strict_40Div_Buf100"],
        "Blend_60MF_40_H20269_Bias8 (2%cash)": sim_sleeve_blend(curves["MF_V2_Strict"], eq_h16_8, 0.60, 0.40),
    }
    rows_2016 = [{"strategy": n, **metrics_from_curve(c, h16_start, h16_end)} for n, c in t2a_curves.items()]
    print(f"\n=== Table 2A: H20269.CSI Aligned Window ({h16_start} .. {h16_end}, 10.6y) ===")
    print(pd.DataFrame(rows_2016).to_string(index=False))

    # Table 2B: Long-cycle H20269.CSI proxy overlap (2011..2026)
    h_start = max("2011-01-01", str(idx_h20269.index.min()))
    h_end = min("2026-07-27", str(idx_h20269.index.max()))
    eq_h_bh, _ = sim_contrarian_ma120(idx_h20269, h_start, h_end, buy_and_hold=True)
    eq_h_ma, t_h_ma = sim_contrarian_ma120(idx_h20269, h_start, h_end, buy_and_hold=False)
    t2_curves = {
        "MF_V2_Strict": curves["MF_V2_Strict"],
        "Dividend_LowVol_Strict_Buf100": curves["Dividend_LowVol_Strict_Buf100"],
        "H20269_BuyHold": eq_h_bh,
        f"H20269_MA120_Bias10 (trades={t_h_ma})": eq_h_ma,
        "Blend_60MF_40DivStock": curves["Blend_60MF_Strict_40Div_Buf100"],
        "Blend_60MF_40_H20269_Bias10": sim_sleeve_blend(curves["MF_V2_Strict"], eq_h_ma, 0.60, 0.40),
    }
    rows_long = [{"strategy": name, **metrics_from_curve(c, h_start, h_end)} for name, c in t2_curves.items()]
    print(f"\n=== Table 2B: Long-Cycle H20269.CSI Proxy ({h_start} .. {h_end}) ===")
    print(pd.DataFrame(rows_long).to_string(index=False))

    # Table 3: Calendar-year returns 2019..2026
    cal_map = {
        "MF_V2_Strict": calendar_returns(t1_curves["MF_V2_Strict"]),
        "DivStock_Buf100": calendar_returns(t1_curves["Dividend_LowVol_Strict_Buf100"]),
        "512890_Bias8_2pct": calendar_returns(eq_512890_ma8_2),
        "Blend_DivStock": calendar_returns(t1_curves["Blend_60MF_40DivStock"]),
        "Blend_512890_Bias8": calendar_returns(t1_curves["Blend_60MF_40_512890_Bias8 (2%cash)"]),
    }
    yrs = sorted({y for d in cal_map.values() for y in d})
    cal_rows = [{"year": y, **{k: cal_map[k].get(y) for k in cal_map}} for y in yrs]
    print("\n=== Table 3: Calendar-Year Returns % (2019 .. 2026-07-27) ===")
    print(pd.DataFrame(cal_rows).to_string(index=False))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {
                "etf_512890_pk": rows_etf,
                "h20269_2016_2026": rows_2016,
                "h20269_long_cycle": rows_long,
                "calendar_2019_2026": cal_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
