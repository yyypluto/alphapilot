"""Step 2 formal research benchmark:
Compare No-Ladder Canary Escape strategies vs Minimalist MA200 + Hysteresis Band
across three windows (1999-2026, 2006-2026, 2022-2026) under the upgraded
BacktestEngine (next_open / slippage / RFR cash interest / delta rebalance),
including cost stress tests, parameter-neighborhood scans, and rolling
Walk-Forward (5Y train -> 2Y OOS test) validation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.canary import calculate_canary_timeline
from backtesting.engine import BacktestEngine
from backtesting.metrics import cagr, calmar_ratio, compute_metrics, max_drawdown, sharpe_ratio, sortino_ratio
from backtesting.strategies.base import Strategy
from backtesting.strategies.hydra_v6 import HydraV6Strategy

# Calibrated on 2006-06-21 -> 2026-06-10 actual QLD vs 2*QQQ - (prev_rfr + spread)/252
SYNTHETIC_QLD_SPREAD = 0.0157


# ─────────────────────────────────────────────────────────
# Data preparation (1999-2026 spliced + calibrated 2x QLD)
# ─────────────────────────────────────────────────────────

def build_spliced_dataset(
    cache_dir: Path = ROOT / "backtesting" / "cache",
    synthetic_spread: float = SYNTHETIC_QLD_SPREAD,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build a continuous 1999-03-10 -> 2026-06-10 daily dataset from local caches:
    - 2006-06-12 .. 2026-06-10: real QQQ, QLD (from 2006-06-21), GLD, SOXX, VIX, RFR
      from bt_hydra_full_20y_20y.csv.
    - 1999-03-10 .. 2006-06-11: QQQ, VIX, RFR from canary_qqq_40y.csv with QQQ
      rescaled by the constant dividend-adjustment overlap ratio (~0.99874).
    - Pre-2006-06-21 QLD: back-cast synthetic 2x daily QQQ using causal prev_rfr + spread.
    """
    c40_path = cache_dir / "canary_qqq_40y.csv"
    h20_path = cache_dir / "bt_hydra_full_20y_20y.csv"

    c40 = pd.read_csv(c40_path, index_col=0, parse_dates=True).sort_index()
    h20 = pd.read_csv(h20_path, index_col=0, parse_dates=True).sort_index()

    overlap = (
        c40[["QQQ"]]
        .join(h20[["QQQ"]], lsuffix="_40", rsuffix="_20", how="inner")
        .dropna()
    )
    ratio = float((overlap["QQQ_20"] / overlap["QQQ_40"]).median())
    ret_diff_max = float(
        (overlap["QQQ_20"].pct_change() - overlap["QQQ_40"].pct_change())
        .abs()
        .dropna()
        .max()
    )

    first_h20_date = h20.index.min()
    pre = c40.loc[(c40.index >= "1999-03-10") & (c40.index < first_h20_date), ["QQQ", "VIX", "RFR"]].copy()
    pre["QQQ"] = pre["QQQ"] * ratio
    pre["QLD"] = np.nan
    pre["GLD"] = np.nan
    pre["SOXX"] = np.nan
    pre = pre[["QQQ", "QLD", "GLD", "SOXX", "VIX", "RFR"]]

    full = pd.concat([pre, h20[["QQQ", "QLD", "GLD", "SOXX", "VIX", "RFR"]]]).sort_index()
    full = full[~full.index.duplicated(keep="last")]

    # Back-cast synthetic QLD prior to first real QLD date (2006-06-21)
    first_real_qld_date = full["QLD"].first_valid_index()
    assert first_real_qld_date is not None
    first_real_qld_pos = full.index.get_loc(first_real_qld_date)
    qqq_vals = full["QQQ"].to_numpy(dtype=float)
    rfr_vals = full["RFR"].ffill().bfill().to_numpy(dtype=float)
    qld_vals = full["QLD"].to_numpy(dtype=float)

    for i in range(first_real_qld_pos - 1, -1, -1):
        r_qqq_next = qqq_vals[i + 1] / qqq_vals[i] - 1.0
        r_qld_next = max(
            2.0 * r_qqq_next - (rfr_vals[i] + synthetic_spread) / 252.0,
            -0.95,
        )
        qld_vals[i] = qld_vals[i + 1] / (1.0 + r_qld_next)

    full["QLD"] = qld_vals

    # Calibration check on real QLD segment
    real_seg = h20[["QQQ", "QLD", "RFR"]].dropna()
    r_qqq = real_seg["QQQ"].pct_change().dropna()
    r_qld = real_seg["QLD"].pct_change().dropna()
    r_rfr = real_seg["RFR"].shift(1).reindex(r_qqq.index).fillna(0.02)
    syn_ret = np.maximum(2.0 * r_qqq - (r_rfr + synthetic_spread) / 252.0, -0.95)
    syn_curve = (1.0 + syn_ret).cumprod()
    act_curve = (1.0 + r_qld).cumprod()

    meta = {
        "full_range": [str(full.index.min().date()), str(full.index.max().date())],
        "rows": int(len(full)),
        "first_real_qld_date": str(first_real_qld_date.date()),
        "overlap_qqq_ratio": ratio,
        "overlap_qqq_max_daily_ret_diff": ret_diff_max,
        "synthetic_qld_spread": synthetic_spread,
        "calibration_2006_2026_syn_cagr": float(cagr(syn_curve)),
        "calibration_2006_2026_act_cagr": float(cagr(act_curve)),
        "calibration_2006_2026_syn_mdd": float(max_drawdown(syn_curve)[0]),
        "calibration_2006_2026_act_mdd": float(max_drawdown(act_curve)[0]),
    }
    return full, meta


# ─────────────────────────────────────────────────────────
# Precomputed causal Canary signal cache
# ─────────────────────────────────────────────────────────

_CANARY_CACHE: Dict[Tuple[str, str, int, str, int], pd.Series] = {}


def get_canary_active_series(
    data: pd.DataFrame,
    ticker: str,
    canary_days: int = 15,
) -> pd.Series:
    if data.empty:
        return pd.Series(False, index=data.index, dtype=bool)
    key = (
        str(data.index[0].date()),
        str(data.index[-1].date()),
        len(data),
        ticker,
        int(canary_days),
    )
    if key in _CANARY_CACHE:
        return _CANARY_CACHE[key]
    if ticker not in data.columns:
        out = pd.Series(False, index=data.index, dtype=bool)
    else:
        tl = calculate_canary_timeline(data[ticker], canary_days=canary_days)
        if tl.empty or "CanaryActive" not in tl.columns:
            out = pd.Series(False, index=data.index, dtype=bool)
        else:
            reindexed = tl["CanaryActive"].reindex(data.index)
            out = pd.Series(
                [bool(v) if pd.notna(v) else False for v in reindexed.tolist()],
                index=data.index,
                dtype=bool,
            )
    _CANARY_CACHE[key] = out
    return out


# ─────────────────────────────────────────────────────────
# Strategies (strictly causal, warm-up aware)
# ─────────────────────────────────────────────────────────

def _sig(target: Dict[str, float]) -> Tuple[Tuple[str, float], ...]:
    return tuple(sorted((k, round(float(v), 6)) for k, v in target.items()))


class WindowedBuyAndHoldStrategy(Strategy):
    def __init__(self, ticker: str, eval_start: Optional[dt.date] = None):
        super().__init__(ticker=ticker, name=f"Buy & Hold {ticker}")
        self.eval_start = eval_start
        self._entered = False

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        if self._entered:
            return
        if self.eval_start is not None and date < self.eval_start:
            return
        px = bar_data["prices"].get(self.ticker)
        if px is None or px <= 0:
            return
        engine.submit_target_weights({self.ticker: 1.0}, reason="buy_and_hold")
        self._entered = True


class WindowedHydraV6Strategy(HydraV6Strategy):
    """HydraV6Strategy with optional indicator-only warmup before eval_start."""

    def __init__(self, *args: Any, eval_start: Optional[dt.date] = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.eval_start = eval_start

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        if self.eval_start is not None and date < self.eval_start:
            prices = bar_data["prices"]
            px_qqq = prices.get(self.TICKER_QQQ)
            if px_qqq is not None and px_qqq > 0:
                self._ensure_canary_signals(engine)
                self._history_qqq.append(px_qqq)
                soxx_px = prices.get(self.TICKER_SOXX)
                if soxx_px is not None:
                    self._history_soxx.append(soxx_px)
            return
        super().on_bar(date, bar_data, portfolio, engine)


class MA200HysteresisStrategy(Strategy):
    """
    Minimalist trend-filter leverage strategy with hysteresis band & optional
    consecutive-day confirmation to suppress MA whipsaw.

    Modes:
    - Binary hysteresis (use_middle_qqq=False):
        Attack (100% QLD) -> Escape (gld_weight GLD + Cash) when close < MA*(1 - band_down)
          for `confirm_days` consecutive sessions.
        Escape -> Attack when close > MA*(1 + band_up) for `confirm_days` sessions.
        Inside [MA*(1 - band_down), MA*(1 + band_up)]: stay in current state.
    - 3-state band (use_middle_qqq=True):
        close > MA*(1 + band_up) -> Attack (100% QLD)
        close < MA*(1 - band_down) -> Escape (gld_weight GLD + Cash)
        in between -> Defense (100% QQQ)
    """

    def __init__(
        self,
        ma_period: int = 200,
        band_up: float = 0.02,
        band_down: float = 0.02,
        confirm_days: int = 1,
        use_middle_qqq: bool = False,
        gld_weight: float = 0.0,
        eval_start: Optional[dt.date] = None,
        strategy_name: str = "MA200 Hysteresis",
    ):
        super().__init__(ticker="QQQ", name=strategy_name)
        self.ma_period = int(ma_period)
        self.band_up = float(band_up)
        self.band_down = float(band_down)
        self.confirm_days = max(int(confirm_days), 1)
        self.use_middle_qqq = bool(use_middle_qqq)
        self.gld_weight = float(gld_weight)
        self.eval_start = eval_start

        self._history_qqq: List[float] = []
        self._state: Optional[int] = None  # 0=QLD, 1=QQQ, 2=Escape
        self._above_streak: int = 0
        self._below_streak: int = 0
        self._prev_sig: Optional[Tuple[Tuple[str, float], ...]] = None

    def _escape_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        if self.gld_weight > 0 and prices.get("GLD", 0) > 0:
            w = {"GLD": self.gld_weight}
            if 1.0 - self.gld_weight > 1e-6:
                w["CASH"] = 1.0 - self.gld_weight
            return w
        return {"CASH": 1.0}

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        prices = bar_data["prices"]
        px_qqq = prices.get("QQQ")
        if px_qqq is None or px_qqq <= 0:
            return
        self._history_qqq.append(px_qqq)

        n = len(self._history_qqq)
        ma = float(np.mean(self._history_qqq[-self.ma_period:])) if n >= self.ma_period else float(np.mean(self._history_qqq))
        upper = ma * (1.0 + self.band_up)
        lower = ma * (1.0 - self.band_down)

        if px_qqq > upper:
            self._above_streak += 1
            self._below_streak = 0
        elif px_qqq < lower:
            self._below_streak += 1
            self._above_streak = 0
        else:
            self._above_streak = 0
            self._below_streak = 0

        if self._state is None:
            if self.use_middle_qqq:
                if px_qqq > upper:
                    self._state = 0
                elif px_qqq < lower:
                    self._state = 2
                else:
                    self._state = 1
            else:
                self._state = 0 if px_qqq >= ma else 2
        else:
            if self.use_middle_qqq:
                if self._above_streak >= self.confirm_days:
                    self._state = 0
                elif self._below_streak >= self.confirm_days:
                    self._state = 2
                elif lower <= px_qqq <= upper:
                    self._state = 1
            else:
                if self._state == 0 and self._below_streak >= self.confirm_days:
                    self._state = 2
                elif self._state == 2 and self._above_streak >= self.confirm_days:
                    self._state = 0

        if self.eval_start is not None and date < self.eval_start:
            return

        if n < min(30, self.ma_period):
            target = {"QQQ": 1.0}
        elif self._state == 0:
            target = {"QLD": 1.0}
        elif self._state == 1:
            target = {"QQQ": 1.0}
        else:
            target = self._escape_weights(prices)

        sig = _sig(target)
        if sig != self._prev_sig:
            engine.submit_target_weights(target, reason=f"ma_state_{self._state}")
            self._prev_sig = sig


class CanaryNoLadderStrategy(Strategy):
    """
    No-ladder Canary risk-transfer strategy.

    Two canonical architectures compared side-by-side:
    1) canary_action='escape' (Turn 11-14 design):
       - Canary active OR QQQ < MA*(1 - ma_band_down) -> Escape (GLD + Cash, NO ladder).
       - Re-entry gate: Canary cleared AND QQQ > MA*(1 + ma_band_up) (confirmed).
       - Optional SOXX -7%/-5% hysteresis controls QLD vs QQQ while above gate.
    2) canary_action='defense' (V7 No-Ladder + MA hysteresis):
       - QQQ < MA*(1 - ma_band_down) -> Escape (GLD + Cash, NO ladder).
       - Re-entry from Escape requires QQQ > MA*(1 + ma_band_up).
       - Above MA gate: Canary active (or SOXX DD60 < -7%) -> Defense (100% QQQ);
         otherwise Attack (100% QLD).
    """

    def __init__(
        self,
        canary_days: int = 15,
        ma_period: int = 200,
        ma_band_up: float = 0.0,
        ma_band_down: float = 0.0,
        confirm_days: int = 1,
        canary_action: str = "escape",  # 'escape' or 'defense'
        use_soxx: bool = False,
        soxx_def: float = -0.07,
        soxx_recover: float = -0.05,
        soxx_lookback: int = 60,
        gld_weight: float = 0.0,
        reentry_qqq_days: int = 0,
        eval_start: Optional[dt.date] = None,
        strategy_name: str = "Canary No-Ladder",
    ):
        super().__init__(ticker="QQQ", name=strategy_name)
        assert canary_action in {"escape", "defense"}
        self.canary_days = int(canary_days)
        self.ma_period = int(ma_period)
        self.ma_band_up = float(ma_band_up)
        self.ma_band_down = float(ma_band_down)
        self.confirm_days = max(int(confirm_days), 1)
        self.canary_action = canary_action
        self.use_soxx = bool(use_soxx)
        self.soxx_def = float(soxx_def)
        self.soxx_recover = float(soxx_recover)
        self.soxx_lookback = int(soxx_lookback)
        self.gld_weight = float(gld_weight)
        self.reentry_qqq_days = max(int(reentry_qqq_days), 0)
        self.eval_start = eval_start

        self._history_qqq: List[float] = []
        self._history_soxx: List[float] = []
        self._canary_qqq: Optional[pd.Series] = None
        self._canary_soxx: Optional[pd.Series] = None

        self._in_ma_escape: bool = False
        self._in_soxx_defense: bool = False
        self._above_streak: int = 0
        self._below_streak: int = 0
        self._prev_state: Optional[int] = None
        self._qqq_cooldown_left: int = 0
        self._prev_sig: Optional[Tuple[Tuple[str, float], ...]] = None

    def _ensure_signals(self, engine: Any) -> None:
        if self._canary_qqq is not None:
            return
        self._canary_qqq = get_canary_active_series(engine.data, "QQQ", self.canary_days)
        if self.use_soxx and "SOXX" in engine.data.columns:
            self._canary_soxx = get_canary_active_series(engine.data, "SOXX", self.canary_days)
        else:
            self._canary_soxx = pd.Series(False, index=engine.data.index, dtype=bool)

    def _escape_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        if self.gld_weight > 0 and prices.get("GLD", 0) > 0:
            w = {"GLD": self.gld_weight}
            if 1.0 - self.gld_weight > 1e-6:
                w["CASH"] = 1.0 - self.gld_weight
            return w
        return {"CASH": 1.0}

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        prices = bar_data["prices"]
        px_qqq = prices.get("QQQ")
        if px_qqq is None or px_qqq <= 0:
            return

        self._ensure_signals(engine)
        self._history_qqq.append(px_qqq)
        px_soxx = prices.get("SOXX")
        if px_soxx is not None and px_soxx > 0:
            self._history_soxx.append(px_soxx)

        n = len(self._history_qqq)
        ma = float(np.mean(self._history_qqq[-self.ma_period:])) if n >= self.ma_period else float(np.mean(self._history_qqq))
        upper = ma * (1.0 + self.ma_band_up)
        lower = ma * (1.0 - self.ma_band_down)

        if px_qqq > upper:
            self._above_streak += 1
            self._below_streak = 0
        elif px_qqq < lower:
            self._below_streak += 1
            self._above_streak = 0
        else:
            self._above_streak = 0
            self._below_streak = 0

        if self._prev_state is None:
            self._in_ma_escape = px_qqq < ma
        else:
            if not self._in_ma_escape and self._below_streak >= self.confirm_days:
                self._in_ma_escape = True
            elif self._in_ma_escape and self._above_streak >= self.confirm_days:
                self._in_ma_escape = False

        # SOXX 60D DD with hysteresis
        if self.use_soxx and len(self._history_soxx) >= self.soxx_lookback:
            w = self._history_soxx[-self.soxx_lookback:]
            rmax = max(w)
            dd_soxx = (self._history_soxx[-1] / rmax - 1.0) if rmax > 0 else 0.0
            if not self._in_soxx_defense and dd_soxx < self.soxx_def:
                self._in_soxx_defense = True
            elif self._in_soxx_defense and dd_soxx > self.soxx_recover:
                self._in_soxx_defense = False
        else:
            self._in_soxx_defense = False

        ts = pd.Timestamp(date)
        qqq_canary = bool(self._canary_qqq.at[ts]) if ts in self._canary_qqq.index else False
        soxx_canary = bool(self._canary_soxx.at[ts]) if (self._canary_soxx is not None and ts in self._canary_soxx.index) else False
        canary_active = qqq_canary or (soxx_canary if self.canary_action == "defense" and self.use_soxx else False)

        # Determine state: 0=QLD, 1=QQQ, 2=Escape
        if self._in_ma_escape:
            state = 2
        elif self.canary_action == "escape" and canary_active:
            state = 2
        else:
            if self._prev_state == 2 and self.reentry_qqq_days > 0:
                self._qqq_cooldown_left = self.reentry_qqq_days
            if self.canary_action == "defense" and canary_active:
                state = 1
            elif self._in_soxx_defense:
                state = 1
            elif self._qqq_cooldown_left > 0:
                state = 1
                self._qqq_cooldown_left -= 1
            else:
                state = 0

        self._prev_state = state

        if self.eval_start is not None and date < self.eval_start:
            return

        if n < min(30, self.ma_period):
            target = {"QQQ": 1.0}
        elif state == 0:
            target = {"QLD": 1.0}
        elif state == 1:
            target = {"QQQ": 1.0}
        else:
            target = self._escape_weights(prices)

        sig = _sig(target)
        if sig != self._prev_sig:
            engine.submit_target_weights(target, reason=f"canary_state_{state}")
            self._prev_sig = sig


# ─────────────────────────────────────────────────────────
# Window runner helper
# ─────────────────────────────────────────────────────────

def run_window(
    full_data: pd.DataFrame,
    strategy_factory: Callable[[Optional[dt.date]], Strategy],
    eval_start: str,
    eval_end: str,
    warmup_days: int = 260,
    execution_timing: str = "next_open",
    slippage_bps: float = 5.0,
    commission_bps: float = 0.0,
    cash_interest_mode: str = "rfr",
    initial_cash: float = 100_000.0,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """Run strategy on [warmup_start .. eval_end] and compute metrics strictly on [eval_start .. eval_end]."""
    start_ts = pd.Timestamp(eval_start)
    end_ts = pd.Timestamp(eval_end)

    idx = full_data.index
    start_pos = int(idx.searchsorted(start_ts, side="left"))
    end_pos = int(idx.searchsorted(end_ts, side="right"))
    warm_pos = max(0, start_pos - warmup_days)

    sliced = full_data.iloc[warm_pos:end_pos]
    actual_eval_start = idx[start_pos].date()

    strat = strategy_factory(actual_eval_start)
    engine = BacktestEngine(
        data=sliced,
        strategy=strat,
        initial_cash=initial_cash,
        iv_scale=1.0,
        execution_timing=execution_timing,
        slippage_bps=slippage_bps,
        commission_bps=commission_bps,
        cash_interest_mode=cash_interest_mode,
        delta_rebalance=True,
    )
    portfolio = engine.run()
    equity_full = portfolio.get_equity_curve()
    equity = equity_full.loc[equity_full.index >= pd.Timestamp(actual_eval_start)].copy()
    avg_rfr = float(sliced.loc[sliced.index >= pd.Timestamp(actual_eval_start), "RFR"].mean())

    metrics = compute_metrics(
        equity=equity,
        trades=portfolio.trades,
        rfr=avg_rfr,
        portfolio=portfolio,
        execution_meta=engine.execution_metadata(),
    )
    metrics["eval_start"] = str(equity.index.min().date())
    metrics["eval_end"] = str(equity.index.max().date())
    metrics["avg_rfr"] = avg_rfr
    metrics["final_nav"] = float(equity.iloc[-1])
    return equity, metrics


def slice_subperiod_metrics(equity: pd.Series, rfr_series: pd.Series, start: str, end: str) -> Dict[str, float]:
    sub = equity.loc[(equity.index >= pd.Timestamp(start)) & (equity.index <= pd.Timestamp(end))]
    if len(sub) < 5:
        return {"cagr": np.nan, "total_return": np.nan, "mdd": np.nan, "sharpe": np.nan}
    avg_rfr = float(rfr_series.reindex(sub.index).ffill().mean())
    return {
        "total_return": float(sub.iloc[-1] / sub.iloc[0] - 1.0),
        "cagr": float(cagr(sub)),
        "mdd": float(max_drawdown(sub)[0]),
        "sharpe": float(sharpe_ratio(sub, rfr=avg_rfr)),
    }


# ─────────────────────────────────────────────────────────
# Walk-Forward Engine (5Y Train -> 2Y OOS Test, step 2Y)
# ─────────────────────────────────────────────────────────

def run_walk_forward(
    full_data: pd.DataFrame,
    family_name: str,
    param_grid: List[Dict[str, Any]],
    build_strategy: Callable[[Dict[str, Any], Optional[dt.date]], Strategy],
    wf_start_year: int,
    wf_end_date: str,
    train_years: int = 5,
    test_years: int = 2,
    objective: str = "calmar",
    slippage_bps: float = 5.0,
    max_annual_turnover: float = 35.0,
) -> Dict[str, Any]:
    """
    Rolling Walk-Forward:
    For each fold:
      Train = [y, y + train_years - 1]
      Test  = [y + train_years, y + train_years + test_years - 1]
    Select best parameter set on Train under realistic engine (5bps + RFR + next_open),
    freeze it, and run on Test (with 260-day warmup before Test start).
    Stitch all OOS Test daily returns into a continuous OOS equity curve.
    """
    end_ts = pd.Timestamp(wf_end_date)
    folds = []
    oos_return_pieces: List[pd.Series] = []
    total_oos_rebalances = 0
    total_oos_friction_pct = 0.0

    y = wf_start_year
    while True:
        train_start = f"{y}-01-01"
        train_end = f"{y + train_years - 1}-12-31"
        test_start = f"{y + train_years}-01-01"
        test_end_ts = min(pd.Timestamp(f"{y + train_years + test_years - 1}-12-31"), end_ts)
        if pd.Timestamp(test_start) >= end_ts - pd.Timedelta(days=120):
            break
        test_end = str(test_end_ts.date())

        # Grid search on Train
        best_score = -1e9
        best_params = param_grid[0]
        best_train_metrics: Dict[str, Any] = {}

        for params in param_grid:
            _, tm = run_window(
                full_data,
                lambda es, p=params: build_strategy(p, es),
                eval_start=train_start,
                eval_end=train_end,
                slippage_bps=slippage_bps,
            )
            turnover_ok = tm.get("annual_turnover", 0.0) <= max_annual_turnover
            if objective == "calmar":
                score = float(tm["calmar_ratio"]) if np.isfinite(tm["calmar_ratio"]) else -1e6
            else:
                score = float(tm["sharpe_ratio"]) if np.isfinite(tm["sharpe_ratio"]) else -1e6
            if not turnover_ok:
                score -= 10.0
            if score > best_score:
                best_score = score
                best_params = params
                best_train_metrics = tm

        # Evaluate frozen params on OOS Test
        oos_eq, oos_m = run_window(
            full_data,
            lambda es, p=best_params: build_strategy(p, es),
            eval_start=test_start,
            eval_end=test_end,
            slippage_bps=slippage_bps,
        )
        # Benchmark QQQ / QLD on the same OOS fold
        _, qqq_m = run_window(
            full_data,
            lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es),
            eval_start=test_start,
            eval_end=test_end,
            slippage_bps=slippage_bps,
        )
        _, qld_m = run_window(
            full_data,
            lambda es: WindowedBuyAndHoldStrategy("QLD", eval_start=es),
            eval_start=test_start,
            eval_end=test_end,
            slippage_bps=slippage_bps,
        )

        # Daily returns for stitching (preserve first-day return from initial 100k)
        fold_rets = oos_eq.pct_change()
        fold_rets.iloc[0] = oos_eq.iloc[0] / 100_000.0 - 1.0
        oos_return_pieces.append(fold_rets)
        total_oos_rebalances += int(oos_m.get("rebalance_count", 0))
        total_oos_friction_pct += float(oos_m.get("total_friction_cost", 0.0)) / float(oos_eq.mean())

        folds.append(
            {
                "train": f"{train_start[:4]}-{train_end[:4]}",
                "test": f"{test_start[:4]}-{test_end[:4]}",
                "best_params": best_params,
                "is_cagr": best_train_metrics["cagr"],
                "is_mdd": best_train_metrics["max_drawdown"],
                "is_sharpe": best_train_metrics["sharpe_ratio"],
                "is_calmar": best_train_metrics["calmar_ratio"],
                "oos_cagr": oos_m["cagr"],
                "oos_mdd": oos_m["max_drawdown"],
                "oos_sharpe": oos_m["sharpe_ratio"],
                "oos_calmar": oos_m["calmar_ratio"],
                "oos_rebalances": oos_m.get("rebalance_count", 0),
                "oos_turnover": oos_m.get("annual_turnover", 0.0),
                "qqq_oos_cagr": qqq_m["cagr"],
                "qqq_oos_sharpe": qqq_m["sharpe_ratio"],
                "qld_oos_cagr": qld_m["cagr"],
                "qld_oos_sharpe": qld_m["sharpe_ratio"],
                "beat_qqq_sharpe": oos_m["sharpe_ratio"] > qqq_m["sharpe_ratio"],
                "beat_qld_sharpe": oos_m["sharpe_ratio"] > qld_m["sharpe_ratio"],
            }
        )
        y += test_years

    stitched_rets = pd.concat(oos_return_pieces)
    stitched_rets = stitched_rets[~stitched_rets.index.duplicated(keep="first")].sort_index()
    stitched_eq = 100_000.0 * (1.0 + stitched_rets).cumprod()
    avg_rfr = float(full_data["RFR"].reindex(stitched_eq.index).ffill().mean())
    mdd_val, _ = max_drawdown(stitched_eq)

    mean_is_sharpe = float(np.mean([f["is_sharpe"] for f in folds]))
    mean_oos_sharpe = float(np.mean([f["oos_sharpe"] for f in folds]))
    mean_is_calmar = float(np.mean([f["is_calmar"] for f in folds]))
    mean_oos_calmar = float(np.mean([f["oos_calmar"] for f in folds]))

    return {
        "family": family_name,
        "objective": objective,
        "oos_range": [str(stitched_eq.index.min().date()), str(stitched_eq.index.max().date())],
        "n_folds": len(folds),
        "oos_total_return": float(stitched_eq.iloc[-1] / 100_000.0 - 1.0),
        "oos_cagr": float(cagr(stitched_eq)),
        "oos_mdd": float(mdd_val),
        "oos_sharpe": float(sharpe_ratio(stitched_eq, rfr=avg_rfr)),
        "oos_sortino": float(sortino_ratio(stitched_eq, rfr=avg_rfr)),
        "oos_calmar": float(calmar_ratio(stitched_eq)),
        "oos_rebalances": total_oos_rebalances,
        "mean_fold_turnover": float(np.mean([f["oos_turnover"] for f in folds])),
        "mean_is_sharpe": mean_is_sharpe,
        "mean_oos_sharpe": mean_oos_sharpe,
        "sharpe_retention": mean_oos_sharpe / mean_is_sharpe if mean_is_sharpe != 0 else np.nan,
        "mean_is_calmar": mean_is_calmar,
        "mean_oos_calmar": mean_oos_calmar,
        "beat_qqq_sharpe_folds": f"{sum(f['beat_qqq_sharpe'] for f in folds)}/{len(folds)}",
        "beat_qld_sharpe_folds": f"{sum(f['beat_qld_sharpe'] for f in folds)}/{len(folds)}",
        "folds": folds,
        "equity": stitched_eq,
    }


# ─────────────────────────────────────────────────────────
# Main experiment suite
# ─────────────────────────────────────────────────────────

def fmt_row(name: str, m: Dict[str, Any]) -> str:
    return (
        f"{name:<36} | "
        f"{m['cagr']*100:6.2f}% | "
        f"{m['max_drawdown']*100:7.2f}% | "
        f"{m['sharpe_ratio']:5.2f} | "
        f"{m['sortino_ratio']:5.2f} | "
        f"{m['calmar_ratio']:5.2f} | "
        f"{m.get('rebalance_count', 0):4d} | "
        f"{m.get('annual_turnover', 0.0):5.1f}x | "
        f"${m.get('total_friction_cost', 0.0):9,.0f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Cost-aware 3-window & Walk-Forward comparison.")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "runs" / "step2_hydra_walkforward_20261125"),
        help="Directory to write CSV/JSON summary outputs",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_data, data_meta = build_spliced_dataset()
    print("=" * 112)
    print("DATASET CALIBRATION SUMMARY")
    print(json.dumps(data_meta, indent=2))
    print("=" * 112)

    all_window_rows: List[Dict[str, Any]] = []

    # ── 1. WINDOW 1: 1999-2026 (eval 2000-03-10 -> 2026-06-10, full dot-com + GFC + COVID + 2022) ──
    w1_strategies: List[Tuple[str, Callable[[Optional[dt.date]], Strategy]]] = [
        ("Buy & Hold QQQ (1x)", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
        ("Buy & Hold QLD (2x syn+real)", lambda es: WindowedBuyAndHoldStrategy("QLD", eval_start=es)),
        ("MA200 极简无缓冲 (Cash)", lambda es: MA200HysteresisStrategy(200, 0.0, 0.0, 1, False, 0.0, es)),
        ("MA200 ±2% 滞后缓冲 (Cash)", lambda es: MA200HysteresisStrategy(200, 0.02, 0.02, 1, False, 0.0, es)),
        ("MA200 ±3% 滞后缓冲 (Cash)", lambda es: MA200HysteresisStrategy(200, 0.03, 0.03, 1, False, 0.0, es)),
        ("MA200 3日确认无缓冲 (Cash)", lambda es: MA200HysteresisStrategy(200, 0.0, 0.0, 3, False, 0.0, es)),
        ("MA200 ±2% 三态缓冲带QQQ (Cash)", lambda es: MA200HysteresisStrategy(200, 0.02, 0.02, 1, True, 0.0, es)),
        ("Canary逃生+MA200闸门 无阶梯 (Cash)", lambda es: CanaryNoLadderStrategy(15, 200, 0.0, 0.0, 1, "escape", False, gld_weight=0.0, eval_start=es)),
        ("Canary逃生+MA200±2% 无阶梯 (Cash)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.0, eval_start=es)),
        ("Canary防御(QQQ)+MA200逃生 无阶梯", lambda es: CanaryNoLadderStrategy(15, 200, 0.0, 0.0, 1, "defense", False, gld_weight=0.0, eval_start=es)),
        ("Canary防御(QQQ)+MA200±2% 无阶梯", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "defense", False, gld_weight=0.0, eval_start=es)),
    ]

    print("\n" + "=" * 112)
    print("WINDOW 1: 2000-03-10 -> 2026-06-10 (26.25Y incl. Dot-Com Crash, 1999 warmup) | Default: next_open(close_fb), 5bps, RFR")
    print(f"{'Strategy':<36} | {'CAGR':>7} | {'MDD':>8} | {'Shrp':>5} | {'Sort':>5} | {'Calm':>5} | {'Reb':>4} | {'Turn':>6} | {'Friction':>10}")
    print("-" * 112)
    w1_curves: Dict[str, pd.Series] = {}
    for name, factory in w1_strategies:
        eq, m = run_window(full_data, factory, "2000-03-10", "2026-06-10", slippage_bps=5.0)
        w1_curves[name] = eq
        print(fmt_row(name, m))
        row = {"window": "2000-2026", "bps": 5.0, "strategy": name}
        row.update({k: v for k, v in m.items() if not isinstance(v, (pd.Series, pd.DataFrame))})
        all_window_rows.append(row)

    # Sub-period stress table on Window 1
    subperiods = [
        ("2000-2002 互联网泡沫", "2000-03-10", "2002-12-31"),
        ("2000-2010 失落十年", "2000-03-10", "2010-12-31"),
        ("2008 金融危机", "2008-01-01", "2008-12-31"),
        ("2011-2019 慢牛", "2011-01-01", "2019-12-31"),
        ("2020 疫情", "2020-01-01", "2020-12-31"),
        ("2022 加息熊市", "2022-01-01", "2022-12-31"),
    ]
    print("\n--- Window 1 Sub-Period Breakdown (Total Return / MDD) ---")
    header = f"{'Strategy':<34} | " + " | ".join(f"{lbl[:10]:>13}" for lbl, _, _ in subperiods)
    print(header)
    print("-" * len(header))
    subperiod_records = []
    for name, eq in w1_curves.items():
        cells = []
        rec = {"strategy": name}
        for lbl, s, e in subperiods:
            sm = slice_subperiod_metrics(eq, full_data["RFR"], s, e)
            cells.append(f"{sm['total_return']*100:+5.1f}%/{sm['mdd']*100:4.0f}%")
            rec[f"{lbl}_ret"] = sm["total_return"]
            rec[f"{lbl}_mdd"] = sm["mdd"]
            rec[f"{lbl}_sharpe"] = sm["sharpe"]
        print(f"{name[:34]:<34} | " + " | ".join(f"{c:>13}" for c in cells))
        subperiod_records.append(rec)

    # ── 2. WINDOW 2 (2006-06-21 -> 2026-06-10, 20Y real ETFs) & WINDOW 3 (2022-01-03 -> 2026-06-10) ──
    real_etf_strategies: List[Tuple[str, Callable[[Optional[dt.date]], Strategy]]] = [
        ("Buy & Hold QQQ (1x)", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
        ("Buy & Hold QLD (2x real)", lambda es: WindowedBuyAndHoldStrategy("QLD", eval_start=es)),
        ("Hydra V6 原版 (含SOXX+阶梯)", lambda es: WindowedHydraV6Strategy(ticker="QQQ", defense_mode="drawdown", eval_start=es)),
        ("Hydra V7 原版 (含SOXX+阶梯)", lambda es: WindowedHydraV6Strategy(ticker="QQQ", defense_mode="canary", eval_start=es)),
        ("Hydra V7 无阶梯 (含SOXX, 20%GLD)", lambda es: WindowedHydraV6Strategy(ticker="QQQ", defense_mode="canary", ladder_thresholds={}, eval_start=es)),
        ("Hydra V7 无阶梯+关SOXX (20%GLD)", lambda es: WindowedHydraV6Strategy(ticker="QQQ", defense_mode="canary", use_soxx=False, ladder_thresholds={}, eval_start=es)),
        ("MA200 极简无缓冲 (Cash)", lambda es: MA200HysteresisStrategy(200, 0.0, 0.0, 1, False, 0.0, es)),
        ("MA200 ±2% 滞后缓冲 (Cash)", lambda es: MA200HysteresisStrategy(200, 0.02, 0.02, 1, False, 0.0, es)),
        ("MA200 ±2% 滞后缓冲 (20%GLD)", lambda es: MA200HysteresisStrategy(200, 0.02, 0.02, 1, False, 0.20, es)),
        ("MA200 ±3% 滞后缓冲 (20%GLD)", lambda es: MA200HysteresisStrategy(200, 0.03, 0.03, 1, False, 0.20, es)),
        ("MA200 ±2% 三态带QQQ (20%GLD)", lambda es: MA200HysteresisStrategy(200, 0.02, 0.02, 1, True, 0.20, es)),
        ("Canary逃生+MA200 无阶梯 (20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.0, 0.0, 1, "escape", False, gld_weight=0.20, eval_start=es)),
        ("Canary逃生+MA200±2% 无阶梯(20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.20, eval_start=es)),
        ("Canary逃生+SOXX-7%+MA200 (20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.0, 0.0, 1, "escape", True, -0.07, -0.05, gld_weight=0.20, eval_start=es)),
        ("Canary防御+MA200±2% 无阶梯(20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "defense", False, gld_weight=0.20, eval_start=es)),
        ("Canary防御+MA200±2% 无阶梯(Cash)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "defense", False, gld_weight=0.0, eval_start=es)),
    ]

    for win_label, s_date, e_date in [
        ("2006-2026", "2006-06-21", "2026-06-10"),
        ("2022-2026", "2022-01-03", "2026-06-10"),
    ]:
        print("\n" + "=" * 112)
        print(f"WINDOW {win_label}: {s_date} -> {e_date} (pre-warmed 260d) | Default: next_open(close_fb), 5bps, RFR")
        print(f"{'Strategy':<36} | {'CAGR':>7} | {'MDD':>8} | {'Shrp':>5} | {'Sort':>5} | {'Calm':>5} | {'Reb':>4} | {'Turn':>6} | {'Friction':>10}")
        print("-" * 112)
        for name, factory in real_etf_strategies:
            eq, m = run_window(full_data, factory, s_date, e_date, slippage_bps=5.0)
            print(fmt_row(name, m))
            row = {"window": win_label, "bps": 5.0, "strategy": name}
            row.update({k: v for k, v in m.items() if not isinstance(v, (pd.Series, pd.DataFrame))})
            all_window_rows.append(row)

    # ── 3. COST STRESS TEST (0 / 5 / 10 / 20 bps) on 2006-2026 ──
    stress_targets = [
        ("Hydra V6 原版", lambda es: WindowedHydraV6Strategy(ticker="QQQ", defense_mode="drawdown", eval_start=es)),
        ("Hydra V7 原版", lambda es: WindowedHydraV6Strategy(ticker="QQQ", defense_mode="canary", eval_start=es)),
        ("MA200 极简无缓冲 (20%GLD)", lambda es: MA200HysteresisStrategy(200, 0.0, 0.0, 1, False, 0.20, es)),
        ("MA200 ±2% 滞后缓冲 (20%GLD)", lambda es: MA200HysteresisStrategy(200, 0.02, 0.02, 1, False, 0.20, es)),
        ("Canary逃生+MA200±2% 无阶梯(20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=0.20, eval_start=es)),
        ("Canary防御+MA200±2% 无阶梯(20%GLD)", lambda es: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "defense", False, gld_weight=0.20, eval_start=es)),
    ]
    print("\n" + "=" * 112)
    print("COST STRESS TEST (2006-06-21 -> 2026-06-10) | CAGR / Sharpe across 0, 5, 10, 20 bps one-way slippage")
    print(f"{'Strategy':<36} | {'0 bps':>14} | {'5 bps':>14} | {'10 bps':>14} | {'20 bps':>14} | {'Decay(0->20)':>12}")
    print("-" * 112)
    stress_rows = []
    for name, factory in stress_targets:
        res_by_bps = {}
        for bps in [0.0, 5.0, 10.0, 20.0]:
            _, m = run_window(full_data, factory, "2006-06-21", "2026-06-10", slippage_bps=bps)
            res_by_bps[bps] = m
            stress_rows.append({"strategy": name, "bps": bps, "cagr": m["cagr"], "mdd": m["max_drawdown"], "sharpe": m["sharpe_ratio"], "calmar": m["calmar_ratio"], "rebalances": m["rebalance_count"], "turnover": m["annual_turnover"]})
        decay = (res_by_bps[20.0]["cagr"] - res_by_bps[0.0]["cagr"]) * 100
        print(
            f"{name:<36} | "
            f"{res_by_bps[0.0]['cagr']*100:5.2f}% / {res_by_bps[0.0]['sharpe_ratio']:4.2f} | "
            f"{res_by_bps[5.0]['cagr']*100:5.2f}% / {res_by_bps[5.0]['sharpe_ratio']:4.2f} | "
            f"{res_by_bps[10.0]['cagr']*100:5.2f}% / {res_by_bps[10.0]['sharpe_ratio']:4.2f} | "
            f"{res_by_bps[20.0]['cagr']*100:5.2f}% / {res_by_bps[20.0]['sharpe_ratio']:4.2f} | "
            f"{decay:+10.2f}pp"
        )

    # ── 4. PARAMETER NEIGHBORHOOD PLATEAU SCAN (MA period x Hysteresis Band) ──
    print("\n" + "=" * 112)
    print("PARAMETER NEIGHBORHOOD SCAN (MA200+Hysteresis, Cash, 5bps) | Sharpe (Calmar) on 2000-2026 vs 2006-2026")
    ma_list = [150, 175, 200, 225, 250]
    band_list = [0.0, 0.01, 0.02, 0.03, 0.04]
    nb_rows = []
    for win_lbl, s_dt in [("2000-2026", "2000-03-10"), ("2006-2026", "2006-06-21")]:
        print(f"\n[{win_lbl}] rows=MA period, cols=Band (±%)")
        print(f"{'MA/Band':<8} | " + " | ".join(f"{'±'+str(int(b*100))+'%':>15}" for b in band_list))
        for ma_p in ma_list:
            cells = []
            for b in band_list:
                _, m = run_window(
                    full_data,
                    lambda es, mp=ma_p, bd=b: MA200HysteresisStrategy(mp, bd, bd, 1, False, 0.0, es),
                    s_dt,
                    "2026-06-10",
                    slippage_bps=5.0,
                )
                cells.append(f"{m['sharpe_ratio']:4.2f} ({m['calmar_ratio']:4.2f}, {m['rebalance_count']:3d})")
                nb_rows.append({"window": win_lbl, "ma_period": ma_p, "band": b, "cagr": m["cagr"], "mdd": m["max_drawdown"], "sharpe": m["sharpe_ratio"], "calmar": m["calmar_ratio"], "rebalances": m["rebalance_count"]})
            print(f"{ma_p:<8} | " + " | ".join(f"{c:>15}" for c in cells))

    # ── 5. WALK-FORWARD VALIDATION (5Y Train -> 2Y OOS Test, step 2Y) ──
    ma_grid = [
        {"ma_period": mp, "band": bd, "confirm_days": cd}
        for mp in [150, 200, 250]
        for bd in [0.0, 0.01, 0.02, 0.03]
        for cd in [1, 3]
    ]
    canary_escape_grid = [
        {"canary_days": cdays, "ma_period": mp, "band": bd}
        for cdays in [10, 15, 20]
        for mp in [150, 200, 250]
        for bd in [0.0, 0.02, 0.03]
    ]
    canary_defense_grid = [
        {"canary_days": cdays, "ma_period": mp, "band": bd}
        for cdays in [10, 15, 20]
        for mp in [150, 200, 250]
        for bd in [0.0, 0.02, 0.03]
    ]

    wf_results = []
    for wf_label, wf_start_y, gld_w in [
        ("WF_2000_2026 (OOS 2005-2026, Cash)", 2000, 0.0),
        ("WF_2007_2026 (OOS 2012-2026, 20%GLD)", 2007, 0.20),
    ]:
        print("\n" + "=" * 112)
        print(f"WALK-FORWARD VALIDATION: {wf_label} | 5Y Train -> 2Y OOS Test (5bps, RFR, next_open)")
        print("=" * 112)

        r_ma_wf = run_walk_forward(
            full_data,
            f"WF-Opt MA200+Hyst ({wf_label[:12]})",
            ma_grid,
            lambda p, es, gw=gld_w: MA200HysteresisStrategy(p["ma_period"], p["band"], p["band"], p["confirm_days"], False, gw, es),
            wf_start_year=wf_start_y,
            wf_end_date="2026-06-10",
            objective="calmar",
            slippage_bps=5.0,
        )
        r_can_esc_wf = run_walk_forward(
            full_data,
            f"WF-Opt Canary-Escape ({wf_label[:12]})",
            canary_escape_grid,
            lambda p, es, gw=gld_w: CanaryNoLadderStrategy(p["canary_days"], p["ma_period"], p["band"], p["band"], 1, "escape", False, gld_weight=gw, eval_start=es),
            wf_start_year=wf_start_y,
            wf_end_date="2026-06-10",
            objective="calmar",
            slippage_bps=5.0,
        )
        r_can_def_wf = run_walk_forward(
            full_data,
            f"WF-Opt Canary-Defense ({wf_label[:12]})",
            canary_defense_grid,
            lambda p, es, gw=gld_w: CanaryNoLadderStrategy(p["canary_days"], p["ma_period"], p["band"], p["band"], 1, "defense", False, gld_weight=gw, eval_start=es),
            wf_start_year=wf_start_y,
            wf_end_date="2026-06-10",
            objective="calmar",
            slippage_bps=5.0,
        )

        # Fixed (zero-tuning) counterparts over the exact same OOS span
        oos_start, oos_end = r_ma_wf["oos_range"]
        fixed_entries = []
        for fname, ffac in [
            ("Fixed: Buy & Hold QQQ", lambda es: WindowedBuyAndHoldStrategy("QQQ", eval_start=es)),
            ("Fixed: Buy & Hold QLD", lambda es: WindowedBuyAndHoldStrategy("QLD", eval_start=es)),
            ("Fixed: MA200 ±2% (1d, zero-tuning)", lambda es, gw=gld_w: MA200HysteresisStrategy(200, 0.02, 0.02, 1, False, gw, es)),
            ("Fixed: Canary-Escape+MA200±2%", lambda es, gw=gld_w: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "escape", False, gld_weight=gw, eval_start=es)),
            ("Fixed: Canary-Defense+MA200±2%", lambda es, gw=gld_w: CanaryNoLadderStrategy(15, 200, 0.02, 0.02, 1, "defense", False, gld_weight=gw, eval_start=es)),
        ]:
            _, fm = run_window(full_data, ffac, oos_start, oos_end, slippage_bps=5.0)
            fixed_entries.append((fname, fm))

        print(f"OOS Span: {oos_start} -> {oos_end} ({r_ma_wf['n_folds']} folds)")
        print(f"{'Strategy':<38} | {'CAGR':>7} | {'MDD':>8} | {'Shrp':>5} | {'Sort':>5} | {'Calm':>5} | {'Reb':>4} | {'IS->OOS Shrp':>13} | {'Beat QQQ':>8}")
        print("-" * 112)
        for wf_r in [r_ma_wf, r_can_esc_wf, r_can_def_wf]:
            print(
                f"{wf_r['family']:<38} | "
                f"{wf_r['oos_cagr']*100:6.2f}% | "
                f"{wf_r['oos_mdd']*100:7.2f}% | "
                f"{wf_r['oos_sharpe']:5.2f} | "
                f"{wf_r['oos_sortino']:5.2f} | "
                f"{wf_r['oos_calmar']:5.2f} | "
                f"{wf_r['oos_rebalances']:4d} | "
                f"{wf_r['mean_is_sharpe']:4.2f}->{wf_r['mean_oos_sharpe']:4.2f} ({wf_r['sharpe_retention']*100:3.0f}%) | "
                f"{wf_r['beat_qqq_sharpe_folds']:>8}"
            )
        for fname, fm in fixed_entries:
            print(
                f"{fname:<38} | "
                f"{fm['cagr']*100:6.2f}% | "
                f"{fm['max_drawdown']*100:7.2f}% | "
                f"{fm['sharpe_ratio']:5.2f} | "
                f"{fm['sortino_ratio']:5.2f} | "
                f"{fm['calmar_ratio']:5.2f} | "
                f"{fm.get('rebalance_count', 0):4d} | "
                f"{'(no tuning)':>13} | "
                f"{'—':>8}"
            )

        print("\nPer-fold parameter stability & OOS performance:")
        for wf_r in [r_ma_wf, r_can_esc_wf, r_can_def_wf]:
            print(f"  [{wf_r['family']}]")
            for fl in wf_r["folds"]:
                print(
                    f"    Train {fl['train']} -> OOS {fl['test']} | params={fl['best_params']} | "
                    f"OOS CAGR={fl['oos_cagr']*100:+6.2f}% MDD={fl['oos_mdd']*100:6.2f}% Shrp={fl['oos_sharpe']:+5.2f} "
                    f"(QQQ {fl['qqq_oos_cagr']*100:+6.2f}%/{fl['qqq_oos_sharpe']:+5.2f}, QLD {fl['qld_oos_cagr']*100:+6.2f}%)"
                )

        for wf_r in [r_ma_wf, r_can_esc_wf, r_can_def_wf]:
            clean = {k: v for k, v in wf_r.items() if k != "equity"}
            clean["wf_suite"] = wf_label
            wf_results.append(clean)

    # Save structured artifacts
    pd.DataFrame(all_window_rows).to_csv(out_dir / "window_comparison.csv", index=False)
    pd.DataFrame(subperiod_records).to_csv(out_dir / "subperiod_breakdown_2000_2026.csv", index=False)
    pd.DataFrame(stress_rows).to_csv(out_dir / "cost_stress_2006_2026.csv", index=False)
    pd.DataFrame(nb_rows).to_csv(out_dir / "param_neighborhood_ma200.csv", index=False)
    with open(out_dir / "walk_forward_summary.json", "w", encoding="utf-8") as f:
        json.dump({"data_meta": data_meta, "walk_forward": wf_results}, f, ensure_ascii=False, indent=2)

    print(f"\nSaved all Step 2 artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
