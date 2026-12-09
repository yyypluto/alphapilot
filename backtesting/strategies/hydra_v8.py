"""
Hydra V8: Canary defense + option-based attack.

State machine:
- State 0 (Attack): PMCC or LEAPS-only on QQQ
- State 1 (Defense): 100% QQQ
- State 2 (Escape): GLD + cash + ladder dip-buy QQQ

This keeps the repaired V6/V7 state logic and only swaps the attack leg.
"""

import datetime as dt
from typing import Any, Dict, Literal, Optional

from backtesting.engine import OptionPosition
from backtesting.options_pricing import BlackScholes
from backtesting.strategies.hydra_v6 import HydraV6Strategy


class HydraV8Strategy(HydraV6Strategy):
    """Hydra state machine with a PMCC or LEAPS-only attack leg."""

    def __init__(
        self,
        ticker: str = "QQQ",
        strategy_name: str = "Hydra V8 Canary + PMCC",
        attack_mode: Literal["pmcc", "leaps"] = "pmcc",
        leaps_dte: int = 365,
        leaps_delta: float = 0.80,
        short_dte: int = 37,
        short_delta: float = 0.20,
        roll_threshold_dte: int = 90,
        max_leaps_spend_fraction: float = 0.70,
        **kwargs: Any,
    ):
        super().__init__(
            ticker=ticker,
            strategy_name=strategy_name,
            defense_mode="canary",
            **kwargs,
        )
        self.attack_mode = attack_mode
        self.leaps_dte = leaps_dte
        self.leaps_delta = leaps_delta
        self.short_dte = short_dte
        self.short_delta = short_delta
        self.roll_threshold_dte = roll_threshold_dte
        self.max_leaps_spend_fraction = max_leaps_spend_fraction

        self._leaps_position: Optional[OptionPosition] = None
        self._short_position: Optional[OptionPosition] = None
        self._last_short_open_date: Optional[dt.date] = None

        if self.attack_mode not in {"pmcc", "leaps"}:
            raise ValueError("attack_mode must be 'pmcc' or 'leaps'")

    def _resolve_contract_count(self, portfolio_cash: float, premium_per_share: float) -> int:
        contract_cost = premium_per_share * 100
        if contract_cost <= 0:
            return 0

        affordable = int(portfolio_cash // contract_cost)
        if affordable <= 0:
            return 0

        budget = portfolio_cash * self.max_leaps_spend_fraction
        target_contracts = max(1, int(budget // contract_cost))
        return min(target_contracts, affordable)

    def _close_attack_positions(
        self,
        date: dt.date,
        px: float,
        sigma: float,
        rfr: float,
        portfolio: Any,
    ) -> None:
        if self._short_position is not None and self._short_position in portfolio.option_positions:
            dte = self._short_position.days_to_expiry(date)
            close_price = BlackScholes.call_price(
                px,
                self._short_position.strike,
                max(dte, 1) / 365.0,
                rfr,
                sigma,
            )
            portfolio.close_option(self._short_position, close_price, date, "EXIT_ATTACK")
        self._short_position = None

        if self._leaps_position is not None and self._leaps_position in portfolio.option_positions:
            dte = self._leaps_position.days_to_expiry(date)
            close_price = BlackScholes.call_price(
                px,
                self._leaps_position.strike,
                max(dte, 1) / 365.0,
                rfr,
                sigma,
            )
            portfolio.close_option(self._leaps_position, close_price, date, "EXIT_ATTACK")
        self._leaps_position = None

    def _sell_all_stocks(self, prices: Dict[str, float], portfolio: Any, date: dt.date) -> None:
        for ticker in list(portfolio.stock_positions.keys()):
            pos = portfolio.stock_positions[ticker]
            px = prices.get(ticker, pos.cost_basis)
            portfolio.sell_stock(ticker, pos.shares, px, date)

    def _rebalance_stock_target(
        self,
        target: Dict[str, float],
        prices: Dict[str, float],
        portfolio: Any,
        sigma_map: Dict[str, float],
        rfr: float,
        date: dt.date,
        delta_only: bool = True,
    ) -> None:
        portfolio.rebalance_to_weights(
            target,
            prices=prices,
            date=date,
            rfr=rfr,
            sigma_map=sigma_map,
            delta_only=delta_only,
        )

    def _manage_leaps(self, date: dt.date, px: float, sigma: float, rfr: float, portfolio: Any) -> None:
        if self._leaps_position is not None:
            if self._leaps_position not in portfolio.option_positions:
                self._leaps_position = None
            else:
                dte = self._leaps_position.days_to_expiry(date)
                if dte > self.roll_threshold_dte:
                    return

                close_price = BlackScholes.call_price(
                    px,
                    self._leaps_position.strike,
                    max(dte, 1) / 365.0,
                    rfr,
                    sigma,
                )
                portfolio.close_option(self._leaps_position, close_price, date, "ROLL_LEAPS")
                self._leaps_position = None

        if self._leaps_position is None:
            strike = BlackScholes.find_strike_for_delta(
                px,
                self.leaps_dte / 365.0,
                rfr,
                sigma,
                self.leaps_delta,
                "call",
            )
            premium = BlackScholes.call_price(px, strike, self.leaps_dte / 365.0, rfr, sigma)
            num_contracts = self._resolve_contract_count(portfolio.cash, premium)
            if num_contracts <= 0:
                return

            portfolio.open_option(
                self.ticker,
                "call",
                strike,
                date + dt.timedelta(days=self.leaps_dte),
                quantity=num_contracts,
                premium_per_share=premium,
                date=date,
            )
            self._leaps_position = portfolio.option_positions[-1]

    def _manage_short_call(
        self,
        date: dt.date,
        px: float,
        sigma: float,
        rfr: float,
        portfolio: Any,
    ) -> None:
        if self.attack_mode != "pmcc":
            return

        if self._short_position is not None and self._short_position not in portfolio.option_positions:
            self._short_position = None

        if self._short_position is not None:
            dte = self._short_position.days_to_expiry(date)
            if dte <= 3:
                return

            if px >= self._short_position.strike * 0.99:
                close_price = BlackScholes.call_price(
                    px,
                    self._short_position.strike,
                    max(dte, 1) / 365.0,
                    rfr,
                    sigma,
                )
                portfolio.close_option(self._short_position, close_price, date, "CLOSE_BREACH")
                self._short_position = None
            else:
                return

        if self._short_position is None and self._leaps_position is not None:
            if (
                self._last_short_open_date is not None
                and (date - self._last_short_open_date).days < 5
            ):
                return

            strike = BlackScholes.find_strike_for_delta(
                px,
                self.short_dte / 365.0,
                rfr,
                sigma,
                self.short_delta,
                "call",
            )
            if strike <= self._leaps_position.strike:
                strike = self._leaps_position.strike + 5

            premium = BlackScholes.call_price(px, strike, self.short_dte / 365.0, rfr, sigma)
            if premium < 0.10:
                return

            portfolio.open_option(
                self.ticker,
                "call",
                strike,
                date + dt.timedelta(days=self.short_dte),
                quantity=-abs(self._leaps_position.quantity),
                premium_per_share=premium,
                date=date,
            )
            self._short_position = portfolio.option_positions[-1]
            self._last_short_open_date = date

    def _run_attack(self, date: dt.date, px: float, sigma: float, rfr: float, portfolio: Any) -> None:
        self._manage_leaps(date, px, sigma, rfr, portfolio)
        if self._leaps_position is not None:
            self._manage_short_call(date, px, sigma, rfr, portfolio)

    def on_bar(
        self,
        date: dt.date,
        bar_data: dict,
        portfolio: Any,
        engine: Any,
    ) -> None:
        prices = bar_data["prices"]
        px_qqq = prices.get(self.TICKER_QQQ)
        if px_qqq is None or px_qqq <= 0:
            return

        sigma = bar_data["sigma"]
        rfr = bar_data["rfr"]
        sigma_map = bar_data["sigma_map"]

        self._ensure_canary_signals(engine)

        self._history_qqq.append(px_qqq)
        soxx_px = prices.get(self.TICKER_SOXX)
        if soxx_px is not None:
            self._history_soxx.append(soxx_px)

        if len(self._history_qqq) < 30:
            if not portfolio.stock_positions and not portfolio.option_positions:
                shares = int(portfolio.cash // px_qqq)
                if shares > 0:
                    portfolio.buy_stock(self.TICKER_QQQ, shares, px_qqq, date)
            return

        indicators = self._compute_indicators()
        state = self._determine_state(
            px_qqq,
            indicators,
            canary_defense_active=self._current_canary_defense(date),
        )
        state_changed = state != self._prev_state

        if state_changed:
            if self._prev_state == 0:
                self._close_attack_positions(date, px_qqq, sigma, rfr, portfolio)
            if state == 0 and portfolio.stock_positions:
                self._sell_all_stocks(prices, portfolio, date)

        target: Dict[str, float] = {}
        if state == 1:
            target = {self.TICKER_QQQ: 1.0}
        elif state == 2:
            target = self._compute_allocation(state, indicators["dd_qqq"])

        if state == 0:
            self._run_attack(date, px_qqq, sigma, rfr, portfolio)
            self._prev_target = None
        else:
            target_signature = self._target_signature(target)
            if state_changed or target_signature != self._prev_target:
                self._rebalance_stock_target(
                    target,
                    prices,
                    portfolio,
                    sigma_map,
                    rfr,
                    date,
                    delta_only=getattr(engine, "delta_rebalance", True),
                )
            self._prev_target = target_signature

        self._prev_state = state
