"""
CLI runner for the backtesting framework.

Usage:
    python -m backtesting.runner --strategy pmcc --years 10
    python -m backtesting.runner --strategy put_credit_spread --years 5
    python -m backtesting.runner --strategy wheel --years 10
    python -m backtesting.runner --all --years 5
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from backtesting.data import fetch_backtest_data
from backtesting.metrics import format_report
from backtesting.models import BacktestRequest
from backtesting.registry import (
    STRATEGIES,
    create_benchmark,
    create_strategy,
    get_strategy_config,
    resolve_strategy_ticker,
    resolve_strategy_tickers,
)
from backtesting.service import run_backtest


def _create_strategy(name: str):
    """Compatibility wrapper for external imports."""
    return create_strategy(name)


def _create_benchmark(ticker: str):
    """Compatibility wrapper for external imports."""
    return create_benchmark(ticker)


def run_single_strategy(
    strategy_key: str,
    data: Optional[pd.DataFrame],
    initial_cash: float = 100_000.0,
    backend: str = "legacy",
    data_provider: str = "auto",
    ticker_override: Optional[str] = None,
    execution_timing: str = "next_open",
    slippage_bps: float = 5.0,
    commission_bps: float = 0.0,
    cash_interest_mode: str = "rfr",
    cash_interest_rate: float = 0.0,
    delta_rebalance: bool = True,
) -> Tuple[Any, Dict, pd.Series, pd.Series]:
    """Run a single strategy and return portfolio + metrics."""
    config = get_strategy_config(strategy_key)
    ticker = resolve_strategy_ticker(strategy_key, ticker_override)

    print(
        f"\n🚀 运行策略: {config.name} (标的: {ticker}, backend: {backend}, "
        f"timing: {execution_timing}, slippage: {slippage_bps:.1f}bps)"
    )
    print("-" * 50)

    result = run_backtest(
        BacktestRequest(
            strategy_key=strategy_key,
            initial_cash=initial_cash,
            backend=backend,
            data_provider=data_provider,
            ticker_override=ticker_override,
            data=data,
            execution_timing=execution_timing,
            slippage_bps=slippage_bps,
            commission_bps=commission_bps,
            cash_interest_mode=cash_interest_mode,
            cash_interest_rate=cash_interest_rate,
            delta_rebalance=delta_rebalance,
        )
    )
    portfolio = result.raw_portfolio
    metrics = result.metrics
    equity = result.equity
    benchmark_equity = result.benchmark_equity

    # Print report
    report = format_report(metrics, config.name)
    print(report)

    return portfolio, metrics, equity, benchmark_equity


def main():
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    parser = argparse.ArgumentParser(
        description="AlphaPilot Options Backtesting Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m backtesting.runner --strategy pmcc --years 5
  python -m backtesting.runner --strategy wheel --years 10
  python -m backtesting.runner --all --years 5
        """,
    )
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGIES.keys()),
        help="要回测的策略",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="运行所有策略并对比",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=5,
        help="回测年数 (默认: 5)",
    )
    parser.add_argument(
        "--cash",
        type=float,
        default=100_000.0,
        help="初始资金 (默认: $100,000)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="跳过图表生成",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="强制重新下载数据（忽略缓存）",
    )
    parser.add_argument(
        "--backend",
        choices=["legacy", "lean"],
        default="legacy",
        help="回测执行后端 (默认: legacy)",
    )
    parser.add_argument(
        "--data-provider",
        choices=["auto", "yfinance", "tickflow", "akshare"],
        default="auto",
        help="legacy 后端使用的数据源 (默认: auto)",
    )
    parser.add_argument(
        "--ticker",
        help="自定义标的代码（仅对支持自定义 ticker 的策略生效，如 buy_and_hold_custom）",
    )
    parser.add_argument(
        "--execution-timing",
        choices=["next_open", "next_close", "same_close"],
        default="next_open",
        help="成交时机 (默认: next_open，收盘出信号次日开盘成交)",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=5.0,
        help="单边滑点 (bps, 默认: 5.0)",
    )
    parser.add_argument(
        "--commission-bps",
        type=float,
        default=0.0,
        help="单边佣金费率 (bps, 默认: 0.0)",
    )
    parser.add_argument(
        "--cash-interest",
        choices=["rfr", "fixed", "none"],
        default="rfr",
        help="闲置现金计息方式 (默认: rfr)",
    )
    parser.add_argument(
        "--cash-rate",
        type=float,
        default=0.03,
        help="当 --cash-interest=fixed 时的年化利率 (默认: 0.03)",
    )
    parser.add_argument(
        "--no-delta-rebalance",
        action="store_true",
        help="禁用差额调仓（退回旧版全清全买模式）",
    )

    args = parser.parse_args()

    if not args.strategy and not args.all:
        parser.print_help()
        print("\n❌ 请指定 --strategy 或 --all")
        sys.exit(1)

    # Determine which tickers we need
    if args.all:
        strategies_to_run = [key for key in STRATEGIES.keys() if key != "buy_and_hold_custom"]
    else:
        strategies_to_run = [args.strategy]

    if args.ticker and args.all:
        print("\n❌ --all 模式下不能同时指定 --ticker")
        sys.exit(1)

    if args.ticker and not get_strategy_config(args.strategy).allow_custom_ticker:
        print("\n❌ 当前策略不支持自定义 ticker")
        sys.exit(1)

    all_tickers = set()
    for sk in strategies_to_run:
        ticker_override = args.ticker if sk == args.strategy else None
        all_tickers.update(resolve_strategy_tickers(sk, ticker_override))
    all_tickers = sorted(all_tickers)

    # Fetch data
    print(f"\n{'='*60}")
    print(f"📊 AlphaPilot 期权回测框架")
    print(f"{'='*60}")
    print(f"  回测周期: {args.years} 年")
    print(f"  初始资金: ${args.cash:,.0f}")
    print(f"  策略:     {', '.join(strategies_to_run)}")
    print(f"  标的:     {', '.join(all_tickers)}")
    print(f"  数据源:   {args.data_provider}")
    print(f"{'='*60}")

    data = None
    if args.backend == "legacy":
        data = fetch_backtest_data(
            tickers=all_tickers,
            years=args.years,
            provider=args.data_provider,
            force_refresh=args.force_refresh,
            include_ohlc=(args.execution_timing == "next_open"),
        )

    # Run strategies
    all_equity_curves = {}
    all_metrics = {}
    benchmark_curves = {}

    for sk in strategies_to_run:
        try:
            portfolio, metrics, equity, bench_equity = run_single_strategy(
                sk,
                data,
                initial_cash=args.cash,
                backend=args.backend,
                data_provider=args.data_provider,
                ticker_override=args.ticker if sk == args.strategy else None,
                execution_timing=args.execution_timing,
                slippage_bps=args.slippage_bps,
                commission_bps=args.commission_bps,
                cash_interest_mode=args.cash_interest,
                cash_interest_rate=args.cash_rate,
                delta_rebalance=not args.no_delta_rebalance,
            )
        except Exception as exc:
            print(f"\n❌ 回测失败: {exc}")
            sys.exit(1)

        all_equity_curves[STRATEGIES[sk]["name"]] = equity
        all_metrics[STRATEGIES[sk]["name"]] = metrics

        bench_name = f"Buy & Hold {STRATEGIES[sk]['ticker']}"
        if bench_name not in benchmark_curves:
            benchmark_curves[bench_name] = bench_equity

    # Comparison table
    if len(all_metrics) > 1:
        from backtesting.visualizer import print_comparison_table

        print_comparison_table(all_metrics)

    # Plots
    if not args.no_plot:
        from backtesting.visualizer import plot_equity_curves, plot_monthly_heatmap

        # Combine strategy + benchmark curves
        all_curves = {**all_equity_curves, **benchmark_curves}

        plot_equity_curves(
            all_curves,
            title=f"Strategy Comparison — {args.years}Y Backtest (${args.cash:,.0f} Initial Capital)",
            save_path=str(output_dir / f"equity_curves_{args.years}y.png"),
        )

        # Monthly heatmap for each strategy
        for name, equity in all_equity_curves.items():
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
            plot_monthly_heatmap(
                equity,
                strategy_name=name,
                save_path=str(output_dir / f"monthly_{safe_name}_{args.years}y.png"),
            )

    print(f"\n✅ 回测完成！图表保存在: {output_dir}/")


if __name__ == "__main__":
    main()
