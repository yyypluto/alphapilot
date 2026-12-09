"""
Long LEAPS call strategy.

Uses the same long-dated call leg as PMCC but does not sell short calls against it.
This is a cleaner baseline for testing whether the short-call overlay helps or hurts.
"""

import datetime as dt
from typing import Any, Optional

from backtesting.strategies.pmcc import PMCCStrategy


class LEAPSCallStrategy(PMCCStrategy):
    """Buy and roll deep ITM LEAPS calls without the short-call overlay."""

    def __init__(
        self,
        ticker: str = "QQQ",
        leaps_dte: int = 365,
        leaps_delta: float = 0.80,
        roll_threshold_dte: int = 90,
        num_contracts: Optional[int] = None,
        max_leaps_spend_fraction: float = 0.70,
    ):
        super().__init__(
            ticker=ticker,
            leaps_dte=leaps_dte,
            leaps_delta=leaps_delta,
            short_dte=37,
            short_delta=0.20,
            roll_threshold_dte=roll_threshold_dte,
            num_contracts=num_contracts,
            max_leaps_spend_fraction=max_leaps_spend_fraction,
        )
        self.name = "LEAPS Call Only"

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

        sigma = bar_data["sigma"]
        rfr = bar_data["rfr"]
        self._manage_leaps(date, px, sigma, rfr, portfolio)
