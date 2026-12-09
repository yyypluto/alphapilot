"""Step 2b / Follow-up research:
Test whether Continuous Volatility-Targeting (QLD / QQQ / Cash[RFR] + optional GLD)
fixes the binary-switch variance penalty and beats Buy & Hold QQQ more consistently
across 3 windows (2000-2026, 2006-2026, 2022-2026), 11 rolling 2-year folds, and
0/5/10/20 bps cost stress tests.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.strategies.base import Strategy
from research.hydra_step2_walkforward import (
    CanaryNoLadderStrategy,
    MA200HysteresisStrategy,
    WindowedBuyAndHoldStrategy,
    build_spliced_dataset,
    get_canary_active_series,
    run_window,
    slice_subperiod_metrics,
)


def _sig(target: Dict[str, float]) -> Tuple[Tuple[str, float], ...]:
    return tuple(sorted((k, round(float(v), 4)) for k, v in target.items()))


class VolTargetNasdaqStrategy(Strategy):
    """
    Continuous Volatility-Targeting on Nasdaq-100 using only spot ETFs (QLD, QQQ, Cash/SGOV, optional GLD).

    Target Nasdaq leverage:
        L_raw = target_vol / realized_vol
        L = clip(L_raw, 0.0, effective_max_leverage)

    Mapping to spot ETF weights (zero margin required, Schwab-compatible):
        - If gld_core_weight > 0 (risk-budget / diversification overlay):
            Reserve `gld_core_weight` for GLD (when available), and scale equity sleeve
            within remaining `(1 - gld_core_weight)` capital, OR allow QLD to cover
            leverage up to `2 * (1 - gld_core_weight)`.
        - Pure Nasdaq + Cash (gld_core_weight == 0):
            L in [1, 2]: QLD = L - 1, QQQ = 2 - L
            L in [0, 1]: QQQ = L, CASH = 1 - L

    Turnover control:
        Only rebalance when |L - current_L| >= deadband (or regime cap forces an exit).
    """

    def __init__(
        self,
        target_vol: float = 0.22,
        vol_window: int = 20,
        vol_long_window: Optional[int] = None,  # if set, use max(short_vol, long_vol)
        max_leverage: float = 2.0,
        deadband: float = 0.15,
        ma_period: Optional[int] = None,
        ma_band: float = 0.02,
        below_ma_max_lev: float = 0.0,
        use_canary: bool = False,
        canary_days: int = 15,
        canary_max_lev: float = 0.0,
        gld_core_weight: float = 0.0,
        escape_gld_weight: float = 0.0,
        eval_start: Optional[dt.date] = None,
        strategy_name: str = "VolTarget Nasdaq",
    ):
        super().__init__(ticker="QQQ", name=strategy_name)
        self.target_vol = float(target_vol)
        self.vol_window = int(vol_window)
        self.vol_long_window = int(vol_long_window) if vol_long_window else None
        self.max_leverage = float(max_leverage)
        self.deadband = float(deadband)
        self.ma_period = int(ma_period) if ma_period else None
        self.ma_band = float(ma_band)
        self.below_ma_max_lev = float(below_ma_max_lev)
        self.use_canary = bool(use_canary)
        self.canary_days = int(canary_days)
        self.canary_max_lev = float(canary_max_lev)
        self.gld_core_weight = float(gld_core_weight)
        self.escape_gld_weight = float(escape_gld_weight)
        self.eval_start = eval_start

        self._history_qqq: List[float] = []
        self._canary_qqq: Optional[pd.Series] = None
        self._below_ma: bool = False
        self._current_lev: Optional[float] = None
        self._prev_sig: Optional[Tuple[Tuple[str, float], ...]] = None

    def _ensure_signals(self, engine: Any) -> None:
        if self.use_canary and self._canary_qqq is None:
            self._canary_qqq = get_canary_active_series(engine.data, "QQQ", self.canary_days)

    def _realized_vol(self) -> Optional[float]:
        n = len(self._history_qqq)
        if n < self.vol_window + 1:
            return None
        arr = np.asarray(self._history_qqq[-(self.vol_window + 1):], dtype=float)
        rets = np.diff(arr) / arr[:-1]
        vol_short = float(np.std(rets, ddof=1) * np.sqrt(252.0))
        if self.vol_long_window and n >= self.vol_long_window + 1:
            arr_l = np.asarray(self._history_qqq[-(self.vol_long_window + 1):], dtype=float)
            rets_l = np.diff(arr_l) / arr_l[:-1]
            vol_long = float(np.std(rets_l, ddof=1) * np.sqrt(252.0))
            return max(vol_short, vol_long)
        return vol_short

    def _weights_for_leverage(self, lev: float, prices: Dict[str, float], in_escape: bool) -> Dict[str, float]:
        has_gld = prices.get("GLD", 0.0) > 0.0
        gld_w = 0.0
        if has_gld:
            if self.gld_core_weight > 0.0:
                gld_w = self.gld_core_weight
            elif in_escape and self.escape_gld_weight > 0.0:
                gld_w = self.escape_gld_weight

        eq_budget = max(1.0 - gld_w, 0.0)
        # Max achievable Nasdaq beta with QLD within eq_budget is 2 * eq_budget
        lev = float(np.clip(lev, 0.0, 2.0 * eq_budget))

        weights: Dict[str, float] = {}
        if gld_w > 1e-6:
            weights["GLD"] = gld_w

        if lev <= eq_budget:
            if lev > 1e-6:
                weights["QQQ"] = lev
            cash_w = eq_budget - lev
            if cash_w > 1e-6:
                weights["CASH"] = cash_w
        else:
            # Solve: w_qqq + w_qld = eq_budget, 1*w_qqq + 2*w_qld = lev
            w_qld = lev - eq_budget
            w_qqq = eq_budget - w_qld
            if w_qld > 1e-6:
                weights["QLD"] = w_qld
            if w_qqq > 1e-6:
                weights["QQQ"] = w_qqq

        if not weights:
            weights["CASH"] = 1.0
        return weights

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        prices = bar_data["prices"]
        px_qqq = prices.get("QQQ")
        if px_qqq is None or px_qqq <= 0:
            return

        self._ensure_signals(engine)
        self._history_qqq.append(px_qqq)

        # Update MA hysteresis state if enabled
        if self.ma_period is not None:
            n = len(self._history_qqq)
            ma = float(np.mean(self._history_qqq[-self.ma_period:])) if n >= self.ma_period else float(np.mean(self._history_qqq))
            if n == 1:
                self._below_ma = px_qqq < ma
            else:
                if not self._below_ma and px_qqq < ma * (1.0 - self.ma_band):
                    self._below_ma = True
                elif self._below_ma and px_qqq > ma * (1.0 + self.ma_band):
                    self._below_ma = False

        if self.eval_start is not None and date < self.eval_start:
            return

        vol = self._realized_vol()
        if vol is None or vol <= 1e-6:
            desired_lev = 1.0
        else:
            desired_lev = self.target_vol / vol

        cap = self.max_leverage
        in_escape = False
        if self.ma_period is not None and self._below_ma:
            cap = min(cap, self.below_ma_max_lev)
            if self.below_ma_max_lev <= 1e-6:
                in_escape = True

        if self.use_canary and self._canary_qqq is not None:
            ts = pd.Timestamp(date)
            if ts in self._canary_qqq.index and bool(self._canary_qqq.at[ts]):
                cap = min(cap, self.canary_max_lev)
                if self.canary_max_lev <= 1e-6:
                    in_escape = True

        desired_lev = float(np.clip(desired_lev, 0.0, cap))

        # Apply deadband to suppress noisy micro-rebalances; always honor hard exit to 0 or initial entry
        if self._current_lev is None:
            new_lev = desired_lev
        elif desired_lev == 0.0 and self._current_lev > 0.0:
            new_lev = 0.0
        elif self._current_lev == 0.0 and desired_lev > 0.0:
            new_lev = desired_lev
        elif abs(desired_lev - self._current_lev) >= self.deadband:
            new_lev = desired_lev
        else:
            new_lev = self._current_lev

        target = self._weights_for_leverage(new_lev, prices, in_escape)
        sig = _sig(target)
        if sig != self._prev_sig:
            engine.submit_target_weights(target, reason=f"vt_lev_{new_lev:.2f}")
            self._prev_sig = sig
            self._current_lev = new_lev


def summarize_with_anatomy(
    full_data: pd.DataFrame,
    eq_qqq: pd.Series,
    name: str,
    eq: pd.Series,
    m: Dict[str, Any],
) -> Dict[str, Any]:
    r = eq.pct_change().dropna()
    r_q = eq_qqq.pct_change().dropna().reindex(r.index)
    ann_vol = float(r.std() * np.sqrt(252.0))
    beta = float(np.cov(r, r_q)[0, 1] / np.var(r_q)) if len(r) > 2 else np.nan
    rmax = eq.cummax()
    dd = eq / rmax - 1.0
    trough_dt = dd.idxmin()
    peak_dt = eq.loc[:trough_dt].idxmax()
    return {
        "strategy": name,
        "cagr": m["cagr"],
        "ann_vol": ann_vol,
        "beta": beta,
        "mdd": m["max_drawdown"],
        "mdd_period": f"{peak_dt.date()}->{trough_dt.date()}",
        "sharpe": m["sharpe_ratio"],
        "sortino": m["sortino_ratio"],
        "calmar": m["calmar_ratio"],
        "rebalances": m.get("rebalance_count", 0),
        "turnover": m.get("annual_turnover", 0.0),
        "friction": m.get("total_friction_cost", 0.0),
    }


def print_table(rows: List[Dict[str, Any]]) -> None:
    print(
        f"{'Strategy':<36} | {'CAGR':>7} | {'Vol':>5} | {'Beta':>4} | {'MDD':>8} | "
        f"{'Shrp':>5} | {'Sort':>5} | {'Calm':>5} | {'Reb':>4} | {'Turn':>5} | {'MDD Period'}"
    )
    print("-" * 124)
    for r in rows:
        print(
            f"{r['strategy']:<36} | {r['cagr']*100:6.2f}% | {r['ann_vol']*100:4.1f}% | {r['beta']:4.2f} | "
            f"{r['mdd']*100:7.2f}% | {r['sharpe']:5.2f} | {r['sortino']:5.2f} | {r['calmar']:5.2f} | "
            f"{r['rebalances']:4d} | {r['turnover']:4.1f}x | {r['mdd_period']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Continuous Vol-Targeting vs Binary Switch & Buy-and-Hold QQQ.")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "runs" / "step3_voltarget_20261125"),
        help="Output directory",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_data, _ = build_spliced_dataset()

    # ── 1. WINDOW 1: 2000-03-10 -> 2026-06-10 (26.25Y, Cash only) ──
    w1_specs: List[Tuple[str, Callable[[Optional[dt.date]], Strategy]]] = [
        ("Buy & Hold QQQ (1x)", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
        ("Buy & Hold QLD (2x syn+real)", lambda es: WindowedBuyAndHoldStrategy("QLD", eval_start=es)),
        ("Canary逃生+MA200±2% (二元开关)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.0, eval_start=es)),
        ("VT 18% (纯波控, db=0.15)", lambda es: VolTargetNasdaqStrategy(0.18, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 22% (纯波控, db=0.15)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 25% (纯波控, db=0.15)", lambda es: VolTargetNasdaqStrategy(0.25, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 22% max(20d,60d) (纯波控)", lambda es: VolTargetNasdaqStrategy(0.22, 20, 60, 2.0, 0.15, eval_start=es)),
        ("VT 22% + MA200±2% (熊市cap=0)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, eval_start=es)),
        ("VT 22% + MA200±2% (熊市cap=0.5)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.5, eval_start=es)),
        ("VT 25% + MA200±2% (熊市cap=0)", lambda es: VolTargetNasdaqStrategy(0.25, 20, None, 2.0, 0.15, 200, 0.02, 0.0, eval_start=es)),
        ("VT 22% + Canary + MA200±2%", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, eval_start=es)),
        ("VT 25% + Canary + MA200±2%", lambda es: VolTargetNasdaqStrategy(0.25, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, eval_start=es)),
    ]

    all_rows = []
    print("=" * 124)
    print("WINDOW 1: 2000-03-10 -> 2026-06-10 (26.25Y incl. Dot-Com, Cash only) | next_open(close_fb), 5bps, RFR")
    eq_qqq_w1, _ = run_window(full_data, w1_specs[0][1], "2000-03-10", "2026-06-10", slippage_bps=5.0)
    w1_rows = []
    w1_curves: Dict[str, pd.Series] = {}
    for name, fac in w1_specs:
        eq, m = run_window(full_data, fac, "2000-03-10", "2026-06-10", slippage_bps=5.0)
        w1_curves[name] = eq
        r = summarize_with_anatomy(full_data, eq_qqq_w1, name, eq, m)
        w1_rows.append(r)
        all_rows.append({"window": "2000-2026", **r})
    print_table(w1_rows)

    # ── 2. WINDOW 2 (2006-2026) & WINDOW 3 (2022-2026) WITH REAL GLD/QLD ──
    w23_specs: List[Tuple[str, Callable[[Optional[dt.date]], Strategy]]] = [
        ("Buy & Hold QQQ (1x)", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
        ("Buy & Hold QLD (2x real)", lambda es: WindowedBuyAndHoldStrategy("QLD", eval_start=es)),
        ("Canary逃生+MA200±2% (20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.20, eval_start=es)),
        ("VT 22% (纯波控, Cash)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 25% (纯波控, Cash)", lambda es: VolTargetNasdaqStrategy(0.25, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 22% + MA200±2% (避险20%GLD)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, escape_gld_weight=0.20, eval_start=es)),
        ("VT 22% + Canary + MA200±2%(20%GLD)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, escape_gld_weight=0.20, eval_start=es)),
        ("VT 25% + Canary + MA200±2%(20%GLD)", lambda es: VolTargetNasdaqStrategy(0.25, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, escape_gld_weight=0.20, eval_start=es)),
        ("常配20%GLD + VT 22% 纳指 (纯波控)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, gld_core_weight=0.20, eval_start=es)),
        ("常配25%GLD + VT 22% 纳指 (纯波控)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, gld_core_weight=0.25, eval_start=es)),
        ("常配25%GLD + VT 22% + Canary+MA200", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, gld_core_weight=0.25, eval_start=es)),
    ]

    for win_lbl, s_dt, e_dt in [
        ("2006-2026", "2006-06-21", "2026-06-10"),
        ("2022-2026", "2022-01-03", "2026-06-10"),
    ]:
        print("\n" + "=" * 124)
        print(f"WINDOW {win_lbl}: {s_dt} -> {e_dt} (pre-warmed 260d) | next_open(close_fb), 5bps, RFR")
        eq_qqq, _ = run_window(full_data, w23_specs[0][1], s_dt, e_dt, slippage_bps=5.0)
        rows = []
        for name, fac in w23_specs:
            eq, m = run_window(full_data, fac, s_dt, e_dt, slippage_bps=5.0)
            r = summarize_with_anatomy(full_data, eq_qqq, name, eq, m)
            rows.append(r)
            all_rows.append({"window": win_lbl, **r})
        print_table(rows)

    # ── 3. 11 NON-OVERLAPPING 2-YEAR FOLDS (2005-2026, ZERO TUNING) SHARPE WIN-RATE VS QQQ ──
    print("\n" + "=" * 124)
    print("ZERO-TUNING 2-YEAR FOLD WIN-RATE VS BUY & HOLD QQQ (2005-2026, 11 folds, 5bps, RFR)")
    fold_specs = [
        ("Buy & Hold QQQ (1x)", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
        ("Canary逃生+MA200±2% (Cash)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.0, eval_start=es)),
        ("VT 22% (纯波控, Cash)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 22% + MA200±2% (Cash)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, eval_start=es)),
        ("VT 22% + Canary + MA200±2%", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, eval_start=es)),
    ]
    folds_list = [
        ("2005-2006", "2005-01-01", "2006-12-31"),
        ("2007-2008", "2007-01-01", "2008-12-31"),
        ("2009-2010", "2009-01-01", "2010-12-31"),
        ("2011-2012", "2011-01-01", "2012-12-31"),
        ("2013-2014", "2013-01-01", "2014-12-31"),
        ("2015-2016", "2015-01-01", "2016-12-31"),
        ("2017-2018", "2017-01-01", "2018-12-31"),
        ("2019-2020", "2019-01-01", "2020-12-31"),
        ("2021-2022", "2021-01-01", "2022-12-31"),
        ("2023-2024", "2023-01-01", "2024-12-31"),
        ("2025-2026", "2025-01-01", "2026-06-10"),
    ]
    fold_sharpes: Dict[str, List[float]] = {n: [] for n, _ in fold_specs}
    fold_cagrs: Dict[str, List[float]] = {n: [] for n, _ in fold_specs}
    fold_mdds: Dict[str, List[float]] = {n: [] for n, _ in fold_specs}
    for flbl, fs, fe in folds_list:
        for name, fac in fold_specs:
            _, m = run_window(full_data, fac, fs, fe, slippage_bps=5.0)
            fold_sharpes[name].append(m["sharpe_ratio"])
            fold_cagrs[name].append(m["cagr"])
            fold_mdds[name].append(m["max_drawdown"])

    print(f"{'Strategy':<30} | {'Beat QQQ Shrp':>13} | {'Beat QQQ CAGR':>13} | {'Better MDD':>10} | {'Median Shrp':>11} | {'Worst Fold MDD':>14}")
    print("-" * 106)
    qqq_sh = fold_sharpes["Buy & Hold QQQ (1x)"]
    qqq_cg = fold_cagrs["Buy & Hold QQQ (1x)"]
    qqq_md = fold_mdds["Buy & Hold QQQ (1x)"]
    for name, _ in fold_specs:
        sh = fold_sharpes[name]
        cg = fold_cagrs[name]
        md = fold_mdds[name]
        w_sh = sum(a > b for a, b in zip(sh, qqq_sh))
        w_cg = sum(a > b for a, b in zip(cg, qqq_cg))
        w_md = sum(a > b for a, b in zip(md, qqq_md))
        print(
            f"{name:<30} | {w_sh:2d}/11 ({w_sh/11*100:4.0f}%) | {w_cg:2d}/11 ({w_cg/11*100:4.0f}%) | "
            f"{w_md:2d}/11      | {np.median(sh):11.2f} | {min(md)*100:13.2f}%"
        )

    # Also check 8 folds (2011-2026) WITH 25% GLD core overlay vs QQQ!
    print("\n--- 2007-2026 (10 folds) WITH 25% GLD CORE + VT 22% vs Buy & Hold QQQ ---")
    gld_fold_specs = [
        ("Buy & Hold QQQ (1x)", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
        ("常配25%GLD + VT 22% 纳指 (纯波控)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, gld_core_weight=0.25, eval_start=es)),
        ("常配25%GLD + VT 22% + Canary+MA200", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, gld_core_weight=0.25, eval_start=es)),
    ]
    g_sh: Dict[str, List[float]] = {n: [] for n, _ in gld_fold_specs}
    g_cg: Dict[str, List[float]] = {n: [] for n, _ in gld_fold_specs}
    g_md: Dict[str, List[float]] = {n: [] for n, _ in gld_fold_specs}
    for flbl, fs, fe in folds_list[1:]:  # 2007-2026 = 10 folds
        for name, fac in gld_fold_specs:
            _, m = run_window(full_data, fac, fs, fe, slippage_bps=5.0)
            g_sh[name].append(m["sharpe_ratio"])
            g_cg[name].append(m["cagr"])
            g_md[name].append(m["max_drawdown"])

    print(f"{'Strategy':<36} | {'Beat QQQ Shrp':>13} | {'Beat QQQ CAGR':>13} | {'Better MDD':>10} | {'Median Shrp':>11} | {'Worst Fold MDD':>14}")
    print("-" * 112)
    q_sh2, q_cg2, q_md2 = g_sh["Buy & Hold QQQ (1x)"], g_cg["Buy & Hold QQQ (1x)"], g_md["Buy & Hold QQQ (1x)"]
    for name, _ in gld_fold_specs:
        sh, cg, md = g_sh[name], g_cg[name], g_md[name]
        w_sh = sum(a > b for a, b in zip(sh, q_sh2))
        w_cg = sum(a > b for a, b in zip(cg, q_cg2))
        w_md = sum(a > b for a, b in zip(md, q_md2))
        print(
            f"{name:<36} | {w_sh:2d}/10 ({w_sh/10*100:4.0f}%) | {w_cg:2d}/10 ({w_cg/10*100:4.0f}%) | "
            f"{w_md:2d}/10      | {np.median(sh):11.2f} | {min(md)*100:13.2f}%"
        )

    # ── 4. COST STRESS TEST (0 / 5 / 10 / 20 bps) ON 2006-2026 ──
    print("\n" + "=" * 124)
    print("COST STRESS TEST (2006-06-21 -> 2026-06-10) | CAGR / Sharpe across 0, 5, 10, 20 bps")
    stress_specs = [
        ("Canary逃生+MA200±2% (20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.20, eval_start=es)),
        ("VT 22% (纯波控, Cash)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, eval_start=es)),
        ("VT 22% + Canary + MA200±2%(20%GLD)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, escape_gld_weight=0.20, eval_start=es)),
        ("常配25%GLD + VT 22% 纳指 (纯波控)", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, gld_core_weight=0.25, eval_start=es)),
        ("常配25%GLD + VT 22% + Canary+MA200", lambda es: VolTargetNasdaqStrategy(0.22, 20, None, 2.0, 0.15, 200, 0.02, 0.0, True, 15, 0.0, gld_core_weight=0.25, eval_start=es)),
    ]
    print(f"{'Strategy':<36} | {'0 bps':>14} | {'5 bps':>14} | {'10 bps':>14} | {'20 bps':>14} | {'Decay(0->20)':>12}")
    print("-" * 116)
    for name, fac in stress_specs:
        by_bps = {}
        for bps in [0.0, 5.0, 10.0, 20.0]:
            _, m = run_window(full_data, fac, "2006-06-21", "2026-06-10", slippage_bps=bps)
            by_bps[bps] = m
        decay = (by_bps[20.0]["cagr"] - by_bps[0.0]["cagr"]) * 100
        print(
            f"{name:<36} | "
            f"{by_bps[0.0]['cagr']*100:5.2f}% / {by_bps[0.0]['sharpe_ratio']:4.2f} | "
            f"{by_bps[5.0]['cagr']*100:5.2f}% / {by_bps[5.0]['sharpe_ratio']:4.2f} | "
            f"{by_bps[10.0]['cagr']*100:5.2f}% / {by_bps[10.0]['sharpe_ratio']:4.2f} | "
            f"{by_bps[20.0]['cagr']*100:5.2f}% / {by_bps[20.0]['sharpe_ratio']:4.2f} | "
            f"{decay:+10.2f}pp"
        )

    pd.DataFrame(all_rows).to_csv(out_dir / "voltarget_3windows.csv", index=False)
    print(f"\nSaved Step 3 Vol-Targeting results to: {out_dir}")


if __name__ == "__main__":
    main()
