"""
Backtest verification for the contrarian MA-bias dividend low-volatility strategy.

Compares:
- 0. Buy & Hold (full exposure)
- 1A. Positive trend filter: above MA250 buy, below MA250 cash
- 1B. Positive trend filter: above MA120 buy, below MA120 cash
- 2A. Contrarian MA120 bias: default 100%, trim to 50% when price >= MA120 * (1 + threshold),
      re-enter 100% when price <= MA120
- 2B. Contrarian MA30 bias (counter-example from the article: MA30 +6% trim to 50%)
- 3. Core 70% + Contrarian bands: default 70%, add to 100% when price <= MA120 * 0.95,
     trim to 40% when price >= MA120 * 1.10, return to 70% on MA120 cross

Also runs:
- Parameter sensitivity scan (MA window x upper bias threshold) on 512890.SH
- Cross-ETF generalization across cached A-share and HK dividend low-vol ETFs
"""

from __future__ import annotations

import datetime as dt
import sys
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.engine import BacktestEngine
from backtesting.metrics import compute_metrics
from backtesting.strategies.base import Strategy
from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy

CACHE_DIR = ROOT / "backtesting" / "cache"

CACHED_UNIVERSE = [
    ("512890.SH", "华泰柏瑞中证红利低波ETF", CACHE_DIR / "divlow_512890_sh_tickflow_15y.csv"),
    ("515100.SH", "景顺长城红利低波100ETF", CACHE_DIR / "divlow_515100_sh_tickflow_15y.csv"),
    ("515300.SH", "嘉实沪深300红利低波ETF", CACHE_DIR / "divlow_515300_sh_tickflow_15y.csv"),
    ("560150.SH", "泰康中证红利低波ETF", CACHE_DIR / "divlow_560150_sh_tickflow_15y.csv"),
    ("159545.SZ", "易方达恒生港股通高股息低波ETF", CACHE_DIR / "divlow_159545_sz_tickflow_15y.csv"),
    ("000922.SH", "中证红利指数(价格指数,不含息)", CACHE_DIR / "divlow_000922_sh_akshare_20y.csv"),
]


def load_cached_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df


class SimpleMATrendStrategy(Strategy):
    """Positive trend following: 100% when price >= MA, 0% when price < MA."""

    def __init__(self, ticker: str, ma_period: int = 250):
        super().__init__(ticker=ticker, name=f"Trend MA{ma_period}")
        self.ma_period = ma_period
        self._history: list[float] = []
        self._target: float | None = None

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        px = bar_data["prices"].get(self.ticker)
        if px is None or px <= 0:
            return
        self._history.append(float(px))
        if len(self._history) < self.ma_period:
            # Stay invested before MA warms up? No, wait until MA is ready or hold 100%.
            # To be fair with Buy & Hold on full window, hold 100% until MA warms up.
            if self._target != 1.0:
                self._target = 1.0
                engine.submit_target_weights({self.ticker: 1.0}, reason="warmup_hold")
            return

        ma = sum(self._history[-self.ma_period :]) / self.ma_period
        desired = 1.0 if px >= ma else 0.0
        if desired != self._target:
            self._target = desired
            if desired > 0:
                engine.submit_target_weights({self.ticker: 1.0}, reason="trend_buy")
            else:
                engine.submit_target_weights({"CASH": 1.0}, reason="trend_stop")


class ContrarianMABiasStrategy(Strategy):
    """
    Contrarian MA-bias strategy (Article 2A):
    - Default full exposure (100%), never stop-loss on downside.
    - When price >= MA * (1 + upper_bias), trim exposure to `reduced_weight` (default 50%).
    - When reduced and price <= MA * (1 + reentry_bias), restore to 100%.
    """

    def __init__(
        self,
        ticker: str,
        ma_period: int = 120,
        upper_bias: float = 0.10,
        reentry_bias: float = 0.0,
        reduced_weight: float = 0.50,
    ):
        super().__init__(ticker=ticker, name=f"Contrarian MA{ma_period} +{upper_bias*100:.0f}%")
        self.ma_period = ma_period
        self.upper_bias = upper_bias
        self.reentry_bias = reentry_bias
        self.reduced_weight = reduced_weight
        self._history: list[float] = []
        self._state: str = "init"  # "full" or "reduced"
        self.events: list[dict[str, Any]] = []

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        px = bar_data["prices"].get(self.ticker)
        if px is None or px <= 0:
            return
        self._history.append(float(px))

        if self._state == "init":
            self._state = "full"
            engine.submit_target_weights({self.ticker: 1.0}, reason="initial_entry")
            return

        if len(self._history) < self.ma_period:
            return

        ma = sum(self._history[-self.ma_period :]) / self.ma_period
        bias = px / ma - 1.0

        if self._state == "full" and bias >= self.upper_bias:
            self._state = "reduced"
            engine.submit_target_weights(
                {self.ticker: self.reduced_weight, "CASH": 1.0 - self.reduced_weight},
                reason="trim_overheated",
            )
            self.events.append(
                {
                    "date": str(date),
                    "action": f"TRIM -> {self.reduced_weight:.0%}",
                    "price": round(px, 4),
                    "ma": round(ma, 4),
                    "bias_pct": round(bias * 100, 2),
                }
            )
        elif self._state == "reduced" and bias <= self.reentry_bias:
            self._state = "full"
            engine.submit_target_weights({self.ticker: 1.0}, reason="reenter_ma")
            self.events.append(
                {
                    "date": str(date),
                    "action": "REENTER -> 100%",
                    "price": round(px, 4),
                    "ma": round(ma, 4),
                    "bias_pct": round(bias * 100, 2),
                }
            )


class CoreContrarianGridStrategy(Strategy):
    """
    Core 70% + Contrarian MA120 grid (Article Strategy 3 spirit):
    - Base allocation: 70% equity, 30% cash
    - When bias >= +10%: trim to 40%
    - When bias <= -5%: add to 100%
    - When in trimmed state and bias <= 0%: return to 70%
    - When in boosted state and bias >= 0%: return to 70%
    """

    def __init__(
        self,
        ticker: str,
        ma_period: int = 120,
        upper_bias: float = 0.10,
        lower_bias: float = -0.05,
        core_weight: float = 0.70,
        low_weight: float = 0.40,
        high_weight: float = 1.00,
    ):
        super().__init__(ticker=ticker, name=f"Core {core_weight:.0%} + Grid")
        self.ma_period = ma_period
        self.upper_bias = upper_bias
        self.lower_bias = lower_bias
        self.core_weight = core_weight
        self.low_weight = low_weight
        self.high_weight = high_weight
        self._history: list[float] = []
        self._state: str = "init"  # "core", "trimmed", "boosted"

    def on_bar(self, date: dt.date, bar_data: dict, portfolio: Any, engine: Any) -> None:
        px = bar_data["prices"].get(self.ticker)
        if px is None or px <= 0:
            return
        self._history.append(float(px))

        if self._state == "init":
            self._state = "core"
            engine.submit_target_weights(
                {self.ticker: self.core_weight, "CASH": 1.0 - self.core_weight},
                reason="init_core",
            )
            return

        if len(self._history) < self.ma_period:
            return

        ma = sum(self._history[-self.ma_period :]) / self.ma_period
        bias = px / ma - 1.0

        if bias >= self.upper_bias and self._state != "trimmed":
            self._state = "trimmed"
            engine.submit_target_weights(
                {self.ticker: self.low_weight, "CASH": 1.0 - self.low_weight},
                reason="grid_trim",
            )
        elif bias <= self.lower_bias and self._state != "boosted":
            self._state = "boosted"
            engine.submit_target_weights(
                {self.ticker: self.high_weight, "CASH": 1.0 - self.high_weight},
                reason="grid_add",
            )
        elif self._state == "trimmed" and bias <= 0.0:
            self._state = "core"
            engine.submit_target_weights(
                {self.ticker: self.core_weight, "CASH": 1.0 - self.core_weight},
                reason="grid_reset_core",
            )
        elif self._state == "boosted" and bias >= 0.0:
            self._state = "core"
            engine.submit_target_weights(
                {self.ticker: self.core_weight, "CASH": 1.0 - self.core_weight},
                reason="grid_reset_core",
            )


def run_backtest(
    df: pd.DataFrame,
    strategy: Strategy,
    execution_timing: str = "next_close",
    commission_bps: float = 10.0,
    cash_rate: float = 0.02,
) -> dict[str, Any]:
    engine = BacktestEngine(
        data=df,
        strategy=strategy,
        initial_cash=100_000.0,
        iv_scale=1.0,
        execution_timing=execution_timing,
        slippage_bps=0.0,
        commission_bps=commission_bps,
        cash_interest_mode="fixed",
        cash_interest_rate=cash_rate,
    )
    portfolio = engine.run()
    equity = portfolio.get_equity_curve()
    metrics = compute_metrics(equity, trades=portfolio.trades, rfr=cash_rate)
    daily_ret = equity.pct_change().dropna()
    metrics["ann_vol"] = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 1 else 0.0
    metrics["rebalances"] = portfolio.rebalance_count
    metrics["trades"] = len(portfolio.trades)
    return metrics


def main() -> None:
    # 1. Detailed comparison on 512890.SH
    primary_path = CACHE_DIR / "divlow_512890_sh_tickflow_15y.csv"
    df_512890 = load_cached_df(primary_path)
    ticker = "512890.SH"

    print("=" * 105)
    print(
        f"[Part 1] 512890.SH 策略对比 | 区间: {df_512890.index.min().date()} -> {df_512890.index.max().date()} "
        f"({len(df_512890)} 交易日) | 成交: next_close | 费率: 0.1% | 现金年化: 2.0%"
    )
    print("=" * 105)

    strategies = [
        ("0. 全程死拿 (Buy & Hold)", BuyAndHoldStrategy(ticker=ticker)),
        ("1A. 站上MA250买/跌破卖", SimpleMATrendStrategy(ticker=ticker, ma_period=250)),
        ("1B. 站上MA120买/跌破卖", SimpleMATrendStrategy(ticker=ticker, ma_period=120)),
        ("2A. 逆向MA120 +10%减半/回踩接回", ContrarianMABiasStrategy(ticker=ticker, ma_period=120, upper_bias=0.10)),
        ("2B. 反例: 逆向MA30 +6%减半", ContrarianMABiasStrategy(ticker=ticker, ma_period=30, upper_bias=0.06)),
        ("3. 底仓70% + MA120逆向网格(-5%/+10%)", CoreContrarianGridStrategy(ticker=ticker, ma_period=120)),
    ]

    rows = []
    strat_2a: ContrarianMABiasStrategy | None = None
    for label, strat in strategies:
        if label.startswith("2A"):
            strat_2a = strat  # type: ignore[assignment]
        m = run_backtest(df_512890, strat)
        rows.append(
            {
                "策略": label,
                "累计收益": f"{m['total_return']*100:+.2f}%",
                "年化CAGR": f"{m['cagr']*100:+.2f}%",
                "最大回撤": f"{m['max_drawdown']*100:.2f}%",
                "年化波动": f"{m['ann_vol']*100:.2f}%",
                "夏普": f"{m['sharpe_ratio']:.2f}",
                "卡玛": f"{m['calmar_ratio']:.2f}",
                "交易次数": m["trades"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    if strat_2a is not None:
        print("\n[Part 1.1] 512890.SH 策略 2A (MA120 +10% 减半仓) 触发记录:")
        print(pd.DataFrame(strat_2a.events).to_string(index=False))

    # 2. Parameter sensitivity scan on 512890.SH
    print("\n" + "=" * 105)
    print("[Part 2] 512890.SH 逆向乖离率参数稳健性扫描 (MA周期 x 减半仓乖离阈值)")
    print("=" * 105)
    bh_m = run_backtest(df_512890, BuyAndHoldStrategy(ticker=ticker))
    scan_rows = []
    for ma_p, bias_th in product([60, 120, 180, 250], [0.06, 0.08, 0.10, 0.12, 0.15]):
        s = ContrarianMABiasStrategy(ticker=ticker, ma_period=ma_p, upper_bias=bias_th)
        m = run_backtest(df_512890, s)
        scan_rows.append(
            {
                "MA周期": ma_p,
                "减仓阈值": f"+{bias_th*100:.0f}%",
                "年化CAGR": f"{m['cagr']*100:+.2f}%",
                "超额CAGR": f"{(m['cagr']-bh_m['cagr'])*100:+.2f}%",
                "最大回撤": f"{m['max_drawdown']*100:.2f}%",
                "夏普": f"{m['sharpe_ratio']:.2f}",
                "卡玛": f"{m['calmar_ratio']:.2f}",
                "交易次数": m["trades"],
            }
        )
    print(pd.DataFrame(scan_rows).to_string(index=False))

    # 3. Cross-ETF generalization
    print("\n" + "=" * 105)
    print("[Part 3] 跨红利标的泛化验证 (Buy & Hold vs 趋势MA120 vs 逆向MA120 +10%减半)")
    print("=" * 105)
    uni_rows = []
    for sym, name, path in CACHED_UNIVERSE:
        if not path.exists():
            continue
        df_u = load_cached_df(path)
        m_bh = run_backtest(df_u, BuyAndHoldStrategy(ticker=sym))
        m_tr = run_backtest(df_u, SimpleMATrendStrategy(ticker=sym, ma_period=120))
        m_ct = run_backtest(df_u, ContrarianMABiasStrategy(ticker=sym, ma_period=120, upper_bias=0.10))
        uni_rows.append(
            {
                "标的": f"{sym} {name}",
                "区间": f"{df_u.index.min().date()}~{df_u.index.max().date()}",
                "死拿CAGR(回撤)": f"{m_bh['cagr']*100:+.2f}% ({m_bh['max_drawdown']*100:.1f}%)",
                "趋势MA120(回撤)": f"{m_tr['cagr']*100:+.2f}% ({m_tr['max_drawdown']*100:.1f}%)",
                "逆向MA120+10%(回撤)": f"{m_ct['cagr']*100:+.2f}% ({m_ct['max_drawdown']*100:.1f}%)",
                "逆向超额": f"{(m_ct['cagr']-m_bh['cagr'])*100:+.2f}%",
                "逆向交易": m_ct["trades"],
            }
        )
    print(pd.DataFrame(uni_rows).to_string(index=False))


if __name__ == "__main__":
    main()
