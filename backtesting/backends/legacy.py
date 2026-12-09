"""
Legacy backend wrapper around the in-repo backtesting engine.
"""

from __future__ import annotations

import inspect
import pandas as pd

from backtesting.models import BacktestRequest, BacktestResult
from backtesting.registry import (
    create_benchmark,
    create_strategy,
    get_strategy_config,
    resolve_strategy_ticker,
    resolve_strategy_tickers,
)


class LegacyBacktestBackend:
    name = "legacy"

    @staticmethod
    def _resolve_cache_name(request: BacktestRequest) -> str:
        cache_name = request.cache_name or f"bt_{request.strategy_key}"
        if request.strategy_key in {"hydra_v6", "hydra_v7", "hydra_v8"} and cache_name in {
            "bt_hydra_v6",
            "bt_hydra_v7",
            "bt_hydra_v8",
        }:
            return "bt_hydra_v6"
        return cache_name

    def is_available(self) -> bool:
        return True

    def run(self, request: BacktestRequest) -> BacktestResult:
        from backtesting.data import fetch_backtest_data
        from backtesting.engine import BacktestEngine
        from backtesting.metrics import compute_metrics

        config = get_strategy_config(request.strategy_key)
        strategy_ticker = resolve_strategy_ticker(request.strategy_key, request.ticker_override)
        strategy_tickers = list(resolve_strategy_tickers(request.strategy_key, request.ticker_override))
        data = request.data
        if data is None:
            need_ohlc = (
                request.include_ohlc
                if request.include_ohlc is not None
                else request.execution_timing == "next_open"
            )
            fetch_kwargs = dict(
                tickers=strategy_tickers,
                years=request.years,
                cache_name=self._resolve_cache_name(request),
                provider=request.data_provider,
                force_refresh=request.force_refresh,
            )
            if need_ohlc and "include_ohlc" in inspect.signature(fetch_backtest_data).parameters:
                fetch_kwargs["include_ohlc"] = True
            data = fetch_backtest_data(**fetch_kwargs)

        engine_kwargs = dict(
            initial_cash=request.initial_cash,
            iv_scale=config.iv_scale,
            execution_timing=request.execution_timing,
            slippage_bps=request.slippage_bps,
            commission_bps=request.commission_bps,
            min_commission=request.min_commission,
            commission_per_contract=request.commission_per_contract,
            cash_interest_mode=request.cash_interest_mode,
            cash_interest_rate=request.cash_interest_rate,
            cash_interest_spread_bps=request.cash_interest_spread_bps,
            delta_rebalance=request.delta_rebalance,
        )

        strategy = create_strategy(request.strategy_key, ticker_override=request.ticker_override)
        engine = BacktestEngine(
            data=data,
            strategy=strategy,
            **engine_kwargs,
        )
        portfolio = engine.run()
        equity = portfolio.get_equity_curve()

        benchmark_equity = pd.Series(dtype=float)
        benchmark_name = None
        benchmark_ticker = None
        benchmark_for_metrics = None

        if request.strategy_key != "buy_and_hold_custom":
            benchmark_strategy = create_benchmark(strategy_ticker)
            bench_engine = BacktestEngine(
                data=data,
                strategy=benchmark_strategy,
                **engine_kwargs,
            )
            bench_portfolio = bench_engine.run()
            benchmark_equity = bench_portfolio.get_equity_curve()
            benchmark_for_metrics = benchmark_equity
            benchmark_name = f"Buy & Hold {strategy_ticker}"
            benchmark_ticker = strategy_ticker

        avg_rfr = data["RFR"].mean() if "RFR" in data.columns else 0.04
        metrics = compute_metrics(
            equity,
            trades=portfolio.trades,
            rfr=avg_rfr,
            benchmark=benchmark_for_metrics,
            portfolio=portfolio,
            execution_meta=engine.execution_metadata(),
        )

        return BacktestResult(
            backend=self.name,
            strategy=config,
            data=data,
            equity=equity,
            benchmark_equity=benchmark_equity,
            benchmark_name=benchmark_name,
            benchmark_ticker=benchmark_ticker,
            metrics=metrics,
            trades=list(portfolio.trades),
            raw_portfolio=portfolio,
        )
