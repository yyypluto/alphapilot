"""
Dividend low-volatility ETF timing strategy.

Core idea:
1. Use MA250 as the primary trend filter.
2. In an uptrend, use RSI to buy pullbacks and take profit on overheated moves.
3. Stay in cash when price loses the long-term trend.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Sequence

import pandas as pd

from backtesting.strategies.base import Strategy


def _compute_ma_from_history(history: Sequence[float], ma_period: int) -> float | None:
    if not history:
        return None
    window = history[-min(len(history), ma_period):]
    return float(sum(window) / len(window))


def _compute_rsi_from_history(history: Sequence[float], rsi_period: int) -> float | None:
    if len(history) < rsi_period + 1:
        return None

    close = pd.Series(history, dtype=float)
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    avg_gain = gains.ewm(
        alpha=1 / rsi_period,
        adjust=False,
        min_periods=rsi_period,
    ).mean().iloc[-1]
    avg_loss = losses.ewm(
        alpha=1 / rsi_period,
        adjust=False,
        min_periods=rsi_period,
    ).mean().iloc[-1]

    if pd.isna(avg_gain) or pd.isna(avg_loss):
        return None
    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    return float(100 - (100 / (1 + rs)))


class DividendLowVolMA250RSIStrategy(Strategy):
    """MA250 + RSI timing strategy for dividend low-vol ETFs."""

    def __init__(
        self,
        ticker: str = "512890.SH",
        strategy_name: str = "Dividend Low Vol MA250 + RSI",
        ma_period: int = 250,
        rsi_period: int = 14,
        buy_rsi: float = 35.0,
        sell_rsi: float = 75.0,
    ):
        super().__init__(ticker=ticker, name=strategy_name)

        if ma_period <= 1:
            raise ValueError("ma_period must be > 1")
        if rsi_period <= 1:
            raise ValueError("rsi_period must be > 1")
        if not 0 < buy_rsi < sell_rsi < 100:
            raise ValueError("buy_rsi and sell_rsi must satisfy 0 < buy_rsi < sell_rsi < 100")

        self.ma_period = ma_period
        self.rsi_period = rsi_period
        self.buy_rsi = buy_rsi
        self.sell_rsi = sell_rsi

        self._history: list[float] = []
        self._prev_above_ma: bool | None = None
        self._has_started = False

    def _compute_ma(self) -> float | None:
        return _compute_ma_from_history(self._history, self.ma_period)

    def _compute_rsi(self) -> float | None:
        return _compute_rsi_from_history(self._history, self.rsi_period)

    def on_bar(
        self,
        date: dt.date,
        bar_data: dict,
        portfolio: Any,
        engine: Any,
    ) -> None:
        prices = bar_data["prices"]
        px = prices.get(self.ticker)
        if px is None or px <= 0:
            return

        self._history.append(px)

        ma_value = self._compute_ma()
        rsi_value = self._compute_rsi()
        if ma_value is None or rsi_value is None:
            return

        above_ma = px >= ma_value
        crossed_above_ma = self._prev_above_ma is False and above_ma
        current_position = portfolio.stock_positions.get(self.ticker)
        shares_held = current_position.shares if current_position else 0

        should_exit = shares_held > 0 and (not above_ma or rsi_value >= self.sell_rsi)
        should_enter = shares_held == 0 and above_ma and (
            crossed_above_ma
            or (not self._has_started and rsi_value < self.sell_rsi)
            or rsi_value <= self.buy_rsi
        )

        if should_exit:
            engine.submit_target_weights({"CASH": 1.0}, reason="exit")
        elif should_enter:
            engine.submit_target_weights({self.ticker: 1.0}, reason="enter")

        self._prev_above_ma = above_ma
        self._has_started = True


class DividendLowVolMA250RSITieredStrategy(Strategy):
    """
    MA250 regime filter + tiered RSI position sizing.

    Interpretation:
    - In normal/weak RSI states, keep a strategic core position.
    - In overheated states, reduce exposure more aggressively when price is below MA250.
    """

    def __init__(
        self,
        ticker: str = "512890.SH",
        strategy_name: str = "Dividend Low Vol MA250 + RSI Tiered",
        ma_period: int = 250,
        rsi_period: int = 14,
        low_rsi_threshold: float = 35.0,
        high_rsi_threshold: float = 70.0,
        uptrend_weights: tuple[float, float, float] = (0.7, 0.6, 0.3),
        downtrend_weights: tuple[float, float, float] = (0.7, 0.6, 0.0),
    ):
        super().__init__(ticker=ticker, name=strategy_name)

        if ma_period <= 1:
            raise ValueError("ma_period must be > 1")
        if rsi_period <= 1:
            raise ValueError("rsi_period must be > 1")
        if not 0 < low_rsi_threshold < high_rsi_threshold < 100:
            raise ValueError(
                "thresholds must satisfy 0 < low_rsi_threshold < high_rsi_threshold < 100"
            )

        for weights_name, weights in {
            "uptrend_weights": uptrend_weights,
            "downtrend_weights": downtrend_weights,
        }.items():
            if len(weights) != 3:
                raise ValueError(f"{weights_name} must contain exactly 3 weights")
            if any(weight < 0 or weight > 1 for weight in weights):
                raise ValueError(f"{weights_name} must stay within [0, 1]")
            if not (weights[0] >= weights[1] >= weights[2]):
                raise ValueError(f"{weights_name} must be non-increasing")

        self.ma_period = ma_period
        self.rsi_period = rsi_period
        self.low_rsi_threshold = low_rsi_threshold
        self.high_rsi_threshold = high_rsi_threshold
        self.uptrend_weights = uptrend_weights
        self.downtrend_weights = downtrend_weights

        self._history: list[float] = []
        self._prev_target_weight: float | None = None

    def _compute_ma(self) -> float | None:
        return _compute_ma_from_history(self._history, self.ma_period)

    def _compute_rsi(self) -> float | None:
        return _compute_rsi_from_history(self._history, self.rsi_period)

    def _target_weight(self, above_ma: bool, rsi_value: float) -> float:
        weights = self.uptrend_weights if above_ma else self.downtrend_weights
        if rsi_value <= self.low_rsi_threshold:
            return weights[0]
        if rsi_value <= self.high_rsi_threshold:
            return weights[1]
        return weights[2]

    def on_bar(
        self,
        date: dt.date,
        bar_data: dict,
        portfolio: Any,
        engine: Any,
    ) -> None:
        prices = bar_data["prices"]
        px = prices.get(self.ticker)
        if px is None or px <= 0:
            return

        self._history.append(px)

        ma_value = self._compute_ma()
        rsi_value = self._compute_rsi()
        if ma_value is None or rsi_value is None:
            return

        target_weight = self._target_weight(px >= ma_value, rsi_value)
        if self._prev_target_weight is not None and abs(target_weight - self._prev_target_weight) < 1e-9:
            return

        target = {self.ticker: target_weight} if target_weight > 0 else {"CASH": 1.0}
        engine.submit_target_weights(target, reason="tiered_rebalance")

        self._prev_target_weight = target_weight


class DividendLowVolMA250TakeProfitStrategy(Strategy):
    """
    MA250 entry filter + fixed profit-taking.

    Logic:
    - Only use MA250 to decide whether a new long entry is allowed.
    - Once in position, ignore MA250 on the way out.
    - Exit only when this round-trip gains enough or RSI becomes overbought.
    """

    def __init__(
        self,
        ticker: str = "512890.SH",
        strategy_name: str = "Dividend Low Vol MA250 + 10% TP",
        ma_period: int = 250,
        rsi_period: int = 14,
        buy_rsi: float = 35.0,
        overbought_rsi: float = 75.0,
        profit_target: float = 0.10,
    ):
        super().__init__(ticker=ticker, name=strategy_name)

        if ma_period <= 1:
            raise ValueError("ma_period must be > 1")
        if rsi_period <= 1:
            raise ValueError("rsi_period must be > 1")
        if not 0 < buy_rsi < overbought_rsi < 100:
            raise ValueError("buy_rsi and overbought_rsi must satisfy 0 < buy_rsi < overbought_rsi < 100")
        if profit_target <= 0:
            raise ValueError("profit_target must be positive")

        self.ma_period = ma_period
        self.rsi_period = rsi_period
        self.buy_rsi = buy_rsi
        self.overbought_rsi = overbought_rsi
        self.profit_target = profit_target

        self._history: list[float] = []
        self._prev_above_ma: bool | None = None
        self._has_started = False
        self._entry_price: float | None = None

    def _compute_ma(self) -> float | None:
        return _compute_ma_from_history(self._history, self.ma_period)

    def _compute_rsi(self) -> float | None:
        return _compute_rsi_from_history(self._history, self.rsi_period)

    def on_bar(
        self,
        date: dt.date,
        bar_data: dict,
        portfolio: Any,
        engine: Any,
    ) -> None:
        prices = bar_data["prices"]
        px = prices.get(self.ticker)
        if px is None or px <= 0:
            return

        self._history.append(px)

        ma_value = self._compute_ma()
        rsi_value = self._compute_rsi()
        if ma_value is None or rsi_value is None:
            return

        above_ma = px >= ma_value
        crossed_above_ma = self._prev_above_ma is False and above_ma
        current_position = portfolio.stock_positions.get(self.ticker)
        shares_held = current_position.shares if current_position else 0
        entry_price = current_position.cost_basis if current_position else self._entry_price

        reached_profit_target = (
            shares_held > 0
            and entry_price is not None
            and px >= entry_price * (1 + self.profit_target)
        )
        should_exit = shares_held > 0 and (
            reached_profit_target or rsi_value >= self.overbought_rsi
        )
        should_enter = shares_held == 0 and above_ma and (
            crossed_above_ma
            or (not self._has_started and rsi_value < self.overbought_rsi)
            or rsi_value <= self.buy_rsi
        )

        if should_exit:
            engine.submit_target_weights({"CASH": 1.0}, reason="take_profit_exit")
            self._entry_price = None
        elif should_enter:
            engine.submit_target_weights({self.ticker: 1.0}, reason="take_profit_enter")
            self._entry_price = px

        self._prev_above_ma = above_ma
        self._has_started = True


class DividendLowVolRSIOnlyStrategy(Strategy):
    """Pure RSI timing strategy for dividend low-vol ETFs.

    No MA trend filter — only RSI thresholds drive buy/sell decisions.
    Default: buy when RSI ≤ 47, sell when RSI ≥ 63.
    """

    def __init__(
        self,
        ticker: str = "512890.SH",
        strategy_name: str = "Dividend Low Vol RSI Only (47/63)",
        rsi_period: int = 14,
        buy_rsi: float = 47.0,
        sell_rsi: float = 63.0,
    ):
        super().__init__(ticker=ticker, name=strategy_name)

        if rsi_period <= 1:
            raise ValueError("rsi_period must be > 1")
        if not 0 < buy_rsi < sell_rsi < 100:
            raise ValueError("buy_rsi and sell_rsi must satisfy 0 < buy_rsi < sell_rsi < 100")

        self.rsi_period = rsi_period
        self.buy_rsi = buy_rsi
        self.sell_rsi = sell_rsi

        self._history: list[float] = []

    def _compute_rsi(self) -> float | None:
        return _compute_rsi_from_history(self._history, self.rsi_period)

    def on_bar(
        self,
        date: dt.date,
        bar_data: dict,
        portfolio: Any,
        engine: Any,
    ) -> None:
        prices = bar_data["prices"]
        px = prices.get(self.ticker)
        if px is None or px <= 0:
            return

        self._history.append(px)

        rsi_value = self._compute_rsi()
        if rsi_value is None:
            return

        current_position = portfolio.stock_positions.get(self.ticker)
        shares_held = current_position.shares if current_position else 0

        if shares_held > 0 and rsi_value >= self.sell_rsi:
            engine.submit_target_weights({"CASH": 1.0}, reason="rsi_exit")
        elif shares_held == 0 and rsi_value <= self.buy_rsi:
            engine.submit_target_weights({self.ticker: 1.0}, reason="rsi_enter")
