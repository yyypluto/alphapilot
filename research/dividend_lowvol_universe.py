from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.data import fetch_backtest_data
from backtesting.engine import BacktestEngine
from backtesting.metrics import compute_metrics
from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy
from backtesting.strategies.dividend_lowvol_ma250_rsi import (
    DividendLowVolMA250TakeProfitStrategy,
)


@dataclass(frozen=True)
class Candidate:
    ticker: str
    name: str
    group: str


CANDIDATES = [
    Candidate("512890.SH", "华泰柏瑞中证红利低波动ETF", "a_share_lowvol"),
    Candidate("515300.SH", "嘉实沪深300红利低波动ETF", "a_share_lowvol"),
    Candidate("515100.SH", "景顺长城中证红利低波动100ETF", "a_share_lowvol"),
    Candidate("560150.SH", "泰康中证红利低波动ETF", "a_share_lowvol"),
    Candidate("159545.SZ", "易方达恒生港股通高股息低波动ETF", "extended"),
]


def _safe_cache_name(symbol: str) -> str:
    return symbol.lower().replace("^", "idx_").replace(".", "_")


def _run_strategy(data: pd.DataFrame, strategy, initial_cash: float) -> dict:
    engine = BacktestEngine(data=data, strategy=strategy, initial_cash=initial_cash, iv_scale=1.0)
    portfolio = engine.run()
    equity = portfolio.get_equity_curve()
    avg_rfr = float(data["RFR"].mean()) if "RFR" in data.columns else 0.04
    metrics = compute_metrics(equity, trades=portfolio.trades, rfr=avg_rfr)
    metrics["trade_count"] = metrics.get("total_trades", 0)
    return metrics


def _load_candidate_data(candidate: Candidate, years: int, provider: str, force_refresh: bool) -> pd.DataFrame:
    return fetch_backtest_data(
        tickers=[candidate.ticker],
        years=years,
        cache_name=f"divlow_{_safe_cache_name(candidate.ticker)}",
        provider=provider,
        force_refresh=force_refresh,
    )


def _build_default_summary(candidate: Candidate, data: pd.DataFrame, cash: float) -> dict:
    bench = _run_strategy(data, BuyAndHoldStrategy(ticker=candidate.ticker), cash)
    strategy = _run_strategy(
        data,
        DividendLowVolMA250TakeProfitStrategy(ticker=candidate.ticker),
        cash,
    )

    start = data.index.min()
    end = data.index.max()
    span_years = (end - start).days / 365.25 if len(data) > 1 else 0.0

    return {
        "ticker": candidate.ticker,
        "name": candidate.name,
        "group": candidate.group,
        "data_start": start.date().isoformat(),
        "data_end": end.date().isoformat(),
        "rows": len(data),
        "span_years": span_years,
        "strategy_total_return": strategy.get("total_return", 0.0),
        "strategy_cagr": strategy.get("cagr", 0.0),
        "strategy_mdd": strategy.get("max_drawdown", 0.0),
        "strategy_sharpe": strategy.get("sharpe_ratio", 0.0),
        "strategy_calmar": strategy.get("calmar_ratio", 0.0),
        "strategy_trades": strategy.get("trade_count", 0),
        "benchmark_total_return": bench.get("total_return", 0.0),
        "benchmark_cagr": bench.get("cagr", 0.0),
        "benchmark_mdd": bench.get("max_drawdown", 0.0),
        "benchmark_sharpe": bench.get("sharpe_ratio", 0.0),
        "benchmark_calmar": bench.get("calmar_ratio", 0.0),
        "excess_cagr": strategy.get("cagr", 0.0) - bench.get("cagr", 0.0),
        "excess_calmar": strategy.get("calmar_ratio", 0.0) - bench.get("calmar_ratio", 0.0),
    }


def _scan_takeprofit_parameters(candidate: Candidate, data: pd.DataFrame, cash: float) -> dict:
    default = _run_strategy(
        data,
        DividendLowVolMA250TakeProfitStrategy(ticker=candidate.ticker),
        cash,
    )

    best_row: dict | None = None
    for buy_rsi, overbought_rsi, profit_target in product(
        [30.0, 35.0, 40.0],
        [70.0, 75.0, 80.0],
        [0.08, 0.10, 0.12, 0.15],
    ):
        if buy_rsi >= overbought_rsi:
            continue

        metrics = _run_strategy(
            data,
            DividendLowVolMA250TakeProfitStrategy(
                ticker=candidate.ticker,
                buy_rsi=buy_rsi,
                overbought_rsi=overbought_rsi,
                profit_target=profit_target,
            ),
            cash,
        )
        row = {
            "ticker": candidate.ticker,
            "name": candidate.name,
            "buy_rsi": buy_rsi,
            "overbought_rsi": overbought_rsi,
            "profit_target": profit_target,
            "total_return": metrics.get("total_return", 0.0),
            "cagr": metrics.get("cagr", 0.0),
            "max_drawdown": metrics.get("max_drawdown", 0.0),
            "sharpe": metrics.get("sharpe_ratio", 0.0),
            "calmar": metrics.get("calmar_ratio", 0.0),
            "trade_count": metrics.get("trade_count", 0),
        }
        if best_row is None or (
            row["calmar"],
            row["sharpe"],
            row["cagr"],
        ) > (
            best_row["calmar"],
            best_row["sharpe"],
            best_row["cagr"],
        ):
            best_row = row

    assert best_row is not None
    best_row["default_cagr"] = default.get("cagr", 0.0)
    best_row["default_calmar"] = default.get("calmar_ratio", 0.0)
    best_row["default_sharpe"] = default.get("sharpe_ratio", 0.0)
    best_row["delta_cagr"] = best_row["cagr"] - default.get("cagr", 0.0)
    best_row["delta_calmar"] = best_row["calmar"] - default.get("calmar_ratio", 0.0)
    best_row["delta_sharpe"] = best_row["sharpe"] - default.get("sharpe_ratio", 0.0)
    return best_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MA250 + 10% TP across a dividend low-vol ETF universe.")
    parser.add_argument("--years", type=int, default=15, help="Requested lookback window")
    parser.add_argument(
        "--provider",
        choices=["auto", "yfinance", "tickflow", "akshare"],
        default="tickflow",
        help="Data provider",
    )
    parser.add_argument("--cash", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore local cache")
    parser.add_argument("--top-n", type=int, default=3, help="How many longest-history ETFs to run parameter sweeps on")
    args = parser.parse_args()

    summaries: list[dict] = []
    data_by_ticker: dict[str, pd.DataFrame] = {}
    loaded_candidates: list[Candidate] = []

    for candidate in CANDIDATES:
        try:
            data = _load_candidate_data(candidate, args.years, args.provider, args.force_refresh)
        except Exception as exc:
            print(f"⚠️ 跳过 {candidate.ticker} {candidate.name}: {exc}")
            continue
        data_by_ticker[candidate.ticker] = data
        loaded_candidates.append(candidate)
        summaries.append(_build_default_summary(candidate, data, args.cash))

    if not summaries:
        raise RuntimeError("No candidate ETF data available")

    summary_df = pd.DataFrame(summaries).sort_values(
        by=["span_years", "rows"],
        ascending=[False, False],
    )

    print("=" * 120)
    print("Dividend Low-Vol ETF universe ranked by actual tradable history")
    print(
        summary_df[
            [
                "ticker",
                "name",
                "group",
                "data_start",
                "data_end",
                "rows",
                "span_years",
                "strategy_cagr",
                "strategy_mdd",
                "strategy_sharpe",
                "strategy_calmar",
                "benchmark_cagr",
                "benchmark_mdd",
                "benchmark_sharpe",
                "benchmark_calmar",
                "excess_cagr",
                "excess_calmar",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )
    print("=" * 120)

    longest = summary_df.head(args.top_n)
    scans = []
    for _, row in longest.iterrows():
        candidate = next(item for item in loaded_candidates if item.ticker == row["ticker"])
        scans.append(_scan_takeprofit_parameters(candidate, data_by_ticker[candidate.ticker], args.cash))

    scan_df = pd.DataFrame(scans).sort_values(
        by=["delta_calmar", "delta_cagr"],
        ascending=[False, False],
    )

    print("Parameter sweep headroom on the longest-history ETFs")
    print(
        scan_df[
            [
                "ticker",
                "name",
                "buy_rsi",
                "overbought_rsi",
                "profit_target",
                "cagr",
                "max_drawdown",
                "sharpe",
                "calmar",
                "default_cagr",
                "default_calmar",
                "delta_cagr",
                "delta_calmar",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )
    print("=" * 120)


if __name__ == "__main__":
    main()
