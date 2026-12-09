from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.data import fetch_backtest_data
from backtesting.engine import BacktestEngine
from backtesting.metrics import compute_metrics
from backtesting.visualizer import OUTPUT_DIR, plot_equity_curves, print_comparison_table
from backtesting.strategies.buy_and_hold import BuyAndHoldStrategy
from backtesting.strategies.dividend_lowvol_ma250_rsi import (
    DividendLowVolMA250RSIStrategy,
    DividendLowVolMA250TakeProfitStrategy,
    DividendLowVolMA250RSITieredStrategy,
)


def _safe_cache_name(symbol: str) -> str:
    return symbol.lower().replace("^", "idx_").replace(".", "_")


def _run_strategy(data, strategy, cash: float):
    engine = BacktestEngine(data=data, strategy=strategy, initial_cash=cash, iv_scale=1.0)
    portfolio = engine.run()
    equity = portfolio.get_equity_curve()
    avg_rfr = float(data["RFR"].mean()) if "RFR" in data.columns else 0.04
    metrics = compute_metrics(equity, trades=portfolio.trades, rfr=avg_rfr)
    return equity, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dividend low-vol timing variants.")
    parser.add_argument("--ticker", default="512890.SH", help="ETF ticker, e.g. 512890.SH")
    parser.add_argument("--years", type=int, default=12, help="Requested lookback window")
    parser.add_argument(
        "--provider",
        choices=["auto", "yfinance", "tickflow", "akshare"],
        default="tickflow",
        help="Data provider",
    )
    parser.add_argument("--cash", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore local cache")
    args = parser.parse_args()

    cache_name = f"divlow_{_safe_cache_name(args.ticker)}"
    data = fetch_backtest_data(
        tickers=[args.ticker],
        years=args.years,
        cache_name=cache_name,
        provider=args.provider,
        force_refresh=args.force_refresh,
    )

    curves = {}
    metrics_map = {}

    for name, strategy in [
        ("Buy & Hold", BuyAndHoldStrategy(ticker=args.ticker)),
        ("MA250 + RSI Binary", DividendLowVolMA250RSIStrategy(ticker=args.ticker)),
        ("MA250 + RSI Tiered", DividendLowVolMA250RSITieredStrategy(ticker=args.ticker)),
        ("MA250 + 10% TP", DividendLowVolMA250TakeProfitStrategy(ticker=args.ticker)),
    ]:
        equity, metrics = _run_strategy(data, strategy, args.cash)
        curves[name] = equity
        metrics_map[name] = metrics

    image_path = OUTPUT_DIR / f"dividend_lowvol_compare_{args.ticker.replace('.', '_').lower()}_{args.years}y.png"
    plot_equity_curves(
        curves,
        title=f"{args.ticker} Dividend Low Vol Comparison",
        save_path=str(image_path),
        log_scale=False,
    )

    print("=" * 96)
    print(
        f"{args.ticker} | range={data.index.min().date()} -> {data.index.max().date()} | rows={len(data)}"
    )
    print_comparison_table(metrics_map)
    print(f"IMAGE_PATH={image_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
