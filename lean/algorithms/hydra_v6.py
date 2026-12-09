"""
Hydra V6 scaffold for a future LEAN project.

This file is intentionally kept import-safe outside LEAN so the repo can carry
the ported algorithm before the LEAN CLI is installed locally.
"""

from __future__ import annotations

from collections import deque

import numpy as np

try:  # pragma: no cover - exercised only in a real LEAN environment
    from AlgorithmImports import *  # type: ignore  # noqa: F401,F403
except ImportError:  # pragma: no cover - local fallback for syntax checks only
    class QCAlgorithm:  # noqa: D101
        pass

    class Resolution:  # noqa: D101
        DAILY = "Daily"


class HydraV6Algorithm(QCAlgorithm):
    """
    First-pass LEAN port of the Hydra V6 ETF rotation idea.

    The goal here is architectural, not feature-complete parity:
    - preserve the state machine
    - move allocation and execution into a production-grade engine
    - keep research/reporting outside the strategy class
    """

    lookback = 60
    ma_period = 200
    dd_defense = -0.04
    dd_escape_qqq = -0.04
    dd_escape_soxx = -0.10
    dd_soft_qqq = -0.02
    dd_soft_soxx = -0.05
    gld_weight = 0.20
    ladder_thresholds = {
        -0.30: 0.80,
        -0.20: 0.50,
        -0.10: 0.20,
    }

    def initialize(self):
        start_date = self._get_date_parameter("start_date", (2019, 1, 1))
        end_date = self._get_date_parameter("end_date", (2025, 12, 31))
        initial_cash = self._get_int_parameter("initial_cash", 100000)

        self.set_start_date(*start_date)
        self.set_end_date(*end_date)
        self.set_cash(initial_cash)

        self.qqq = self.add_equity("QQQ", Resolution.DAILY).symbol
        self.qld = self.add_equity("QLD", Resolution.DAILY).symbol
        self.gld = self.add_equity("GLD", Resolution.DAILY).symbol
        self.soxx = self.add_equity("SOXX", Resolution.DAILY).symbol

        self.set_warm_up(self.ma_period, Resolution.DAILY)

        self.qqq_history = deque(maxlen=self.ma_period)
        self.soxx_history = deque(maxlen=self.lookback)
        self.prev_state = None

        self.symbol_map = {
            "QQQ": self.qqq,
            "QLD": self.qld,
            "GLD": self.gld,
        }

    def on_data(self, data):
        qqq_price = self.securities[self.qqq].price
        soxx_price = self.securities[self.soxx].price

        if qqq_price <= 0:
            return

        self.qqq_history.append(float(qqq_price))
        if soxx_price > 0:
            self.soxx_history.append(float(soxx_price))

        if self.is_warming_up:
            return

        indicators = self._compute_indicators()
        state = self._determine_state(float(qqq_price), indicators)
        target = self._compute_allocation(state, indicators["dd_qqq"])

        if state != self.prev_state:
            self.liquidate()
            for ticker, weight in target.items():
                if ticker == "CASH":
                    continue
                self.set_holdings(self.symbol_map[ticker], weight)

        self.prev_state = state

    def _compute_indicators(self):
        qqq_arr = np.array(self.qqq_history, dtype=float)
        soxx_arr = np.array(self.soxx_history, dtype=float)

        ma200 = float(np.mean(qqq_arr[-self.ma_period:]))

        dd_qqq = 0.0
        if len(qqq_arr) >= self.lookback:
            window = qqq_arr[-self.lookback:]
            roll_max = np.max(window)
            if roll_max > 0:
                dd_qqq = float((qqq_arr[-1] - roll_max) / roll_max)

        dd_soxx = 0.0
        if len(soxx_arr) >= self.lookback:
            window = soxx_arr[-self.lookback:]
            roll_max = np.max(window)
            if roll_max > 0:
                dd_soxx = float((soxx_arr[-1] - roll_max) / roll_max)

        return {
            "ma200": ma200,
            "dd_qqq": dd_qqq,
            "dd_soxx": dd_soxx,
        }

    def _determine_state(self, qqq_price, indicators):
        ma200 = indicators["ma200"]
        dd_qqq = indicators["dd_qqq"]
        dd_soxx = indicators["dd_soxx"]

        if qqq_price < ma200:
            return 2
        if dd_qqq < self.dd_defense:
            return 1
        if dd_qqq > self.dd_escape_qqq and dd_soxx < self.dd_escape_soxx:
            return 2
        if dd_qqq > self.dd_soft_qqq and dd_soxx < self.dd_soft_soxx:
            return 1
        return 0

    def _compute_allocation(self, state, dd_qqq):
        if state == 0:
            return {"QLD": 1.0}
        if state == 1:
            return {"QQQ": 1.0}

        dip_allocation = 0.0
        for threshold, alloc in sorted(self.ladder_thresholds.items()):
            if dd_qqq < threshold:
                dip_allocation = alloc

        weights = {}
        if dip_allocation > 0:
            weights["QQQ"] = dip_allocation
        weights["GLD"] = self.gld_weight

        cash_weight = 1.0 - sum(weights.values())
        if cash_weight > 0.001:
            weights["CASH"] = cash_weight

        return weights

    def _get_date_parameter(self, name, default):
        raw = getattr(self, "get_parameter", lambda *_: None)(name)
        if not raw:
            return default
        year, month, day = [int(part) for part in raw.split("-")]
        return year, month, day

    def _get_int_parameter(self, name, default):
        raw = getattr(self, "get_parameter", lambda *_: None)(name)
        if not raw:
            return default
        return int(raw)
