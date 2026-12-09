from __future__ import annotations

import argparse
import sys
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
    DividendLowVolMA250RSIStrategy,
)


def _safe_cache_name(symbol: str) -> str:
    return symbol.lower().replace("^", "idx_").replace(".", "_")


def _run_strategy(data: pd.DataFrame, strategy, initial_cash: float) -> tuple[pd.Series, dict]:
    engine = BacktestEngine(data=data, strategy=strategy, initial_cash=initial_cash, iv_scale=1.0)
    portfolio = engine.run()
    equity = portfolio.get_equity_curve()
    avg_rfr = float(data["RFR"].mean()) if "RFR" in data.columns else 0.04
    metrics = compute_metrics(equity, trades=portfolio.trades, rfr=avg_rfr)
    return equity, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore MA250 + RSI timing on a dividend low-vol ETF.")
    parser.add_argument("--ticker", default="512890.SH", help="ETF ticker, e.g. 512890.SH")
    parser.add_argument("--years", type=int, default=8, help="History window in years")
    parser.add_argument(
        "--provider",
        choices=["auto", "yfinance", "tickflow", "akshare"],
        default="auto",
        help="Data provider",
    )
    parser.add_argument("--cash", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore local cache")
    parser.add_argument(
        "--buy-rsi-values",
        nargs="+",
        type=float,
        default=[35.0, 40.0, 45.0, 50.0],
        help="Candidate buy RSI thresholds",
    )
    parser.add_argument(
        "--sell-rsi-values",
        nargs="+",
        type=float,
        default=[65.0, 70.0, 72.0, 75.0, 80.0],
        help="Candidate sell RSI thresholds",
    )
    parser.add_argument("--top", type=int, default=8, help="How many top configs to print")
    args = parser.parse_args()

    data = fetch_backtest_data(
        tickers=[args.ticker],
        years=args.years,
        cache_name=f"divlow_{_safe_cache_name(args.ticker)}",
        provider=args.provider,
        force_refresh=args.force_refresh,
    )

    bench_equity, bench_metrics = _run_strategy(
        data,
        BuyAndHoldStrategy(ticker=args.ticker),
        initial_cash=args.cash,
    )

    results: list[dict] = []
    for buy_rsi, sell_rsi in product(args.buy_rsi_values, args.sell_rsi_values):
        if buy_rsi >= sell_rsi:
            continue

        equity, metrics = _run_strategy(
            data,
            DividendLowVolMA250RSIStrategy(
                ticker=args.ticker,
                ma_period=250,
                rsi_period=14,
                buy_rsi=buy_rsi,
                sell_rsi=sell_rsi,
            ),
            initial_cash=args.cash,
        )
        results.append(
            {
                "ticker": args.ticker,
                "buy_rsi": buy_rsi,
                "sell_rsi": sell_rsi,
                "total_return": metrics.get("total_return", 0.0),
                "cagr": metrics.get("cagr", 0.0),
                "max_drawdown": metrics.get("max_drawdown", 0.0),
                "sharpe_ratio": metrics.get("sharpe_ratio", 0.0),
                "calmar_ratio": metrics.get("calmar_ratio", 0.0),
                "days": len(equity),
                "excess_total_return": metrics.get("total_return", 0.0) - bench_metrics.get("total_return", 0.0),
                "excess_cagr": metrics.get("cagr", 0.0) - bench_metrics.get("cagr", 0.0),
            }
        )

    summary = pd.DataFrame(results).sort_values(
        by=["calmar_ratio", "sharpe_ratio", "total_return"],
        ascending=[False, False, False],
    )

    print("=" * 96)
    print(
        f"{args.ticker} | rows={len(data)} | range={data.index.min().date()} -> {data.index.max().date()}"
    )
    print("-" * 96)
    print("Benchmark (Buy & Hold)")
    print(
        {
            "total_return": round(bench_metrics.get("total_return", 0.0), 4),
            "cagr": round(bench_metrics.get("cagr", 0.0), 4),
            "max_drawdown": round(bench_metrics.get("max_drawdown", 0.0), 4),
            "sharpe_ratio": round(bench_metrics.get("sharpe_ratio", 0.0), 4),
            "calmar_ratio": round(bench_metrics.get("calmar_ratio", 0.0), 4),
        }
    )
    print("-" * 96)
    print("Top parameter sets (sorted by Calmar -> Sharpe -> Total Return)")
    print(
        summary.head(args.top).to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )
    print("=" * 96)


if __name__ == "__main__":
    main()
