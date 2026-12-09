"""
Core backtesting engine.

Provides Portfolio (tracks cash, positions, NAV) and BacktestEngine
(iterates daily bars, calls strategy hooks, handles option expiration).
"""

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtesting.data import extract_primary_tickers, ohlc_column
from backtesting.options_pricing import BlackScholes, OptionType

VALID_EXECUTION_TIMINGS = {"same_close", "next_open", "next_close"}
VALID_CASH_INTEREST_MODES = {"none", "rfr", "fixed"}


# ─────────────────────────────────────────────────────────
# Data classes for positions & trades
# ─────────────────────────────────────────────────────────

@dataclass
class OptionPosition:
    """Represents an open option contract."""

    ticker: str  # underlying
    option_type: OptionType
    strike: float
    expiration: dt.date
    quantity: int  # +1 = long, -1 = short (per contract = 100 shares)
    entry_price: float  # per-share premium at entry
    entry_date: dt.date

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    def days_to_expiry(self, current_date: dt.date) -> int:
        return (self.expiration - current_date).days

    def time_to_expiry_years(self, current_date: dt.date) -> float:
        dte = self.days_to_expiry(current_date)
        return max(dte, 0) / 365.0

    def is_expired(self, current_date: dt.date) -> bool:
        return current_date >= self.expiration

    def intrinsic_value(self, underlying_price: float) -> float:
        if self.option_type == "call":
            return max(underlying_price - self.strike, 0.0)
        return max(self.strike - underlying_price, 0.0)

    def is_itm(self, underlying_price: float) -> bool:
        return self.intrinsic_value(underlying_price) > 0

    def market_value(
        self, underlying_price: float, r: float, sigma: float, current_date: dt.date
    ) -> float:
        """Current market value of this position (per-share, signed by quantity)."""
        T = self.time_to_expiry_years(current_date)
        price_per_share = BlackScholes.price(
            underlying_price, self.strike, T, r, sigma, self.option_type
        )
        return price_per_share * self.quantity * 100


@dataclass
class StockPosition:
    """Represents a stock holding."""

    ticker: str
    shares: int
    cost_basis: float  # average cost per share


@dataclass
class Trade:
    """Record of a completed trade."""

    date: dt.date
    ticker: str
    action: str  # 'BUY_CALL', 'SELL_CALL', 'BUY_PUT', 'SELL_PUT', 'BUY_STOCK', 'SELL_STOCK', 'EXPIRE', 'ASSIGN'
    quantity: int
    price: float  # per-share price
    pnl: float = 0.0  # realized P&L for this trade
    details: str = ""
    fee: float = 0.0
    slippage_cost: float = 0.0
    notional: float = 0.0


# ─────────────────────────────────────────────────────────
# Portfolio
# ─────────────────────────────────────────────────────────

class Portfolio:
    """
    Tracks cash, stock positions, option positions, and daily NAV.
    All option quantities are in contracts (1 contract = 100 shares).
    """

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        slippage_bps: float = 0.0,
        commission_bps: float = 0.0,
        min_commission: float = 0.0,
        commission_per_contract: float = 0.0,
    ):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.slippage_bps = max(float(slippage_bps), 0.0)
        self.commission_bps = max(float(commission_bps), 0.0)
        self.min_commission = max(float(min_commission), 0.0)
        self.commission_per_contract = max(float(commission_per_contract), 0.0)
        self.stock_positions: Dict[str, StockPosition] = {}
        self.option_positions: List[OptionPosition] = []
        self.trades: List[Trade] = []
        self.equity_history: List[Tuple[dt.date, float]] = []
        self.total_commission: float = 0.0
        self.total_slippage: float = 0.0
        self.total_traded_notional: float = 0.0
        self.total_interest_earned: float = 0.0
        self.rebalance_count: int = 0

    def buy_fill_price(self, price: float) -> float:
        return float(price) * (1.0 + self.slippage_bps / 10_000.0)

    def sell_fill_price(self, price: float) -> float:
        return float(price) * max(1.0 - self.slippage_bps / 10_000.0, 0.0)

    def stock_fee(self, notional: float) -> float:
        if notional <= 0 or (self.commission_bps <= 0 and self.min_commission <= 0):
            return 0.0
        return max(notional * (self.commission_bps / 10_000.0), self.min_commission)

    def max_affordable_shares(self, price: float, budget: Optional[float] = None) -> int:
        avail = self.cash if budget is None else min(self.cash, float(budget))
        if avail <= 0 or price <= 0:
            return 0
        fill_px = self.buy_fill_price(price)
        comm_rate = self.commission_bps / 10_000.0
        unit_cost = fill_px * (1.0 + comm_rate)
        if unit_cost <= 0:
            return 0
        shares = int(avail // unit_cost)
        while shares > 0:
            notional = shares * fill_px
            if notional + self.stock_fee(notional) <= avail + 1e-9:
                break
            shares -= 1
        return max(shares, 0)

    def accrue_cash_interest(self, annual_rate: float, days: int) -> float:
        if self.cash <= 0 or annual_rate <= 0 or days <= 0:
            return 0.0
        interest = self.cash * annual_rate * (days / 365.0)
        self.cash += interest
        self.total_interest_earned += interest
        return interest

    def total_stock_value(self, prices: Dict[str, float]) -> float:
        """Sum of all stock holdings at current market prices."""
        total = 0.0
        for ticker, pos in self.stock_positions.items():
            px = prices.get(ticker, pos.cost_basis)
            total += pos.shares * px
        return total

    def total_option_value(
        self,
        prices: Dict[str, float],
        r: float,
        sigma_map: Dict[str, float],
        current_date: dt.date,
    ) -> float:
        """Sum of all option positions at current market value."""
        total = 0.0
        for opt in self.option_positions:
            px = prices.get(opt.ticker, 0)
            sigma = sigma_map.get(opt.ticker, 0.20)
            total += opt.market_value(px, r, sigma, current_date)
        return total

    def nav(
        self,
        prices: Dict[str, float],
        r: float,
        sigma_map: Dict[str, float],
        current_date: dt.date,
    ) -> float:
        """Net Asset Value = cash + stock value + option value."""
        return (
            self.cash
            + self.total_stock_value(prices)
            + self.total_option_value(prices, r, sigma_map, current_date)
        )

    def record_nav(
        self,
        date: dt.date,
        prices: Dict[str, float],
        r: float,
        sigma_map: Dict[str, float],
    ) -> float:
        """Snapshot current NAV and append to history."""
        current_nav = self.nav(prices, r, sigma_map, date)
        self.equity_history.append((date, current_nav))
        return current_nav

    # ── Option operations ──

    def open_option(
        self,
        ticker: str,
        option_type: OptionType,
        strike: float,
        expiration: dt.date,
        quantity: int,
        premium_per_share: float,
        date: dt.date,
    ) -> None:
        """
        Open an option position.

        quantity > 0 → buying (pay premium)
        quantity < 0 → selling (receive premium)
        """
        total_premium = premium_per_share * abs(quantity) * 100
        fee = self.commission_per_contract * abs(quantity)
        if quantity > 0:
            self.cash -= total_premium + fee
            action = f"BUY_{option_type.upper()}"
        else:
            self.cash += total_premium - fee
            action = f"SELL_{option_type.upper()}"
        self.total_commission += fee
        self.total_traded_notional += total_premium

        pos = OptionPosition(
            ticker=ticker,
            option_type=option_type,
            strike=strike,
            expiration=expiration,
            quantity=quantity,
            entry_price=premium_per_share,
            entry_date=date,
        )
        self.option_positions.append(pos)

        self.trades.append(
            Trade(
                date=date,
                ticker=ticker,
                action=action,
                quantity=quantity,
                price=premium_per_share,
                details=f"K={strike:.0f} exp={expiration} Δ={quantity}",
                fee=fee,
                notional=total_premium,
            )
        )

    def close_option(
        self,
        position: OptionPosition,
        close_price_per_share: float,
        date: dt.date,
        reason: str = "CLOSE",
    ) -> float:
        """
        Close an existing option position. Returns realized P&L.
        """
        if position not in self.option_positions:
            return 0.0

        # P&L = (close - entry) * quantity * 100
        # For long: bought at entry, selling at close → (close - entry) * qty * 100
        # For short: sold at entry, buying back at close → (entry - close) * |qty| * 100
        pnl = (close_price_per_share - position.entry_price) * position.quantity * 100

        # Cash adjustment
        notional = close_price_per_share * abs(position.quantity) * 100
        fee = self.commission_per_contract * abs(position.quantity)
        if position.is_long:
            self.cash += notional - fee
        else:
            self.cash -= notional + fee
        pnl -= fee
        self.total_commission += fee
        self.total_traded_notional += notional

        self.option_positions.remove(position)

        self.trades.append(
            Trade(
                date=date,
                ticker=position.ticker,
                action=reason,
                quantity=-position.quantity,
                price=close_price_per_share,
                pnl=pnl,
                details=f"K={position.strike:.0f}",
                fee=fee,
                notional=notional,
            )
        )
        return pnl

    # ── Stock operations ──

    def buy_stock(
        self,
        ticker: str,
        shares: int,
        price: float,
        date: dt.date,
        apply_friction: bool = True,
        clip_to_cash: bool = False,
    ) -> int:
        """Buy shares of stock."""
        if shares <= 0 or price <= 0:
            return 0
        if clip_to_cash:
            shares = min(shares, self.max_affordable_shares(price))
            if shares <= 0:
                return 0

        fill_price = self.buy_fill_price(price) if apply_friction else float(price)
        notional = shares * fill_price
        fee = self.stock_fee(notional) if apply_friction else 0.0
        slippage_cost = max(fill_price - float(price), 0.0) * shares
        total_cost = notional + fee
        self.cash -= total_cost
        self.total_commission += fee
        self.total_slippage += slippage_cost
        self.total_traded_notional += notional

        if ticker in self.stock_positions:
            pos = self.stock_positions[ticker]
            total_shares = pos.shares + shares
            pos.cost_basis = (pos.cost_basis * pos.shares + total_cost) / total_shares
            pos.shares = total_shares
        else:
            self.stock_positions[ticker] = StockPosition(ticker, shares, total_cost / shares)

        self.trades.append(
            Trade(
                date=date,
                ticker=ticker,
                action="BUY_STOCK",
                quantity=shares,
                price=fill_price,
                fee=fee,
                slippage_cost=slippage_cost,
                notional=notional,
            )
        )
        return shares

    def sell_stock(
        self,
        ticker: str,
        shares: int,
        price: float,
        date: dt.date,
        apply_friction: bool = True,
    ) -> float:
        """Sell shares. Returns realized P&L."""
        if ticker not in self.stock_positions or shares <= 0 or price <= 0:
            return 0.0
        pos = self.stock_positions[ticker]
        shares = min(shares, pos.shares)
        if shares <= 0:
            return 0.0

        fill_price = self.sell_fill_price(price) if apply_friction else float(price)
        notional = shares * fill_price
        fee = self.stock_fee(notional) if apply_friction else 0.0
        slippage_cost = max(float(price) - fill_price, 0.0) * shares
        pnl = (fill_price - pos.cost_basis) * shares - fee

        self.cash += notional - fee
        self.total_commission += fee
        self.total_slippage += slippage_cost
        self.total_traded_notional += notional
        pos.shares -= shares

        if pos.shares <= 0:
            del self.stock_positions[ticker]

        self.trades.append(
            Trade(
                date=date,
                ticker=ticker,
                action="SELL_STOCK",
                quantity=shares,
                price=fill_price,
                pnl=pnl,
                fee=fee,
                slippage_cost=slippage_cost,
                notional=notional,
            )
        )
        return pnl

    def rebalance_to_weights(
        self,
        target_weights: Dict[str, float],
        prices: Dict[str, float],
        date: dt.date,
        rfr: float = 0.0,
        sigma_map: Optional[Dict[str, float]] = None,
        delta_only: bool = True,
        min_trade_notional: float = 1.0,
    ) -> bool:
        """Rebalance stock holdings toward target weights using delta trades by default."""
        nav = self.nav(prices, rfr, sigma_map or {}, date)
        if nav <= 0:
            return False

        comm_rate = self.commission_bps / 10_000.0
        target_shares: Dict[str, int] = {}
        for ticker, weight in target_weights.items():
            if ticker == "CASH" or weight <= 0:
                continue
            px = prices.get(ticker)
            if px is None or px <= 0:
                continue
            unit_cost = self.buy_fill_price(px) * (1.0 + comm_rate)
            target_shares[ticker] = int((nav * weight) // unit_cost) if unit_cost > 0 else 0

        traded = False
        for ticker in sorted(list(self.stock_positions.keys())):
            pos = self.stock_positions[ticker]
            px = prices.get(ticker, pos.cost_basis)
            if px is None or px <= 0:
                continue
            want = target_shares.get(ticker, 0) if delta_only else 0
            sell_qty = pos.shares - want
            if sell_qty <= 0:
                continue
            if want > 0 and sell_qty * px < min_trade_notional:
                continue
            self.sell_stock(ticker, sell_qty, px, date)
            traded = True

        for ticker in sorted(target_shares.keys()):
            px = prices.get(ticker)
            if px is None or px <= 0:
                continue
            cur = self.stock_positions[ticker].shares if ticker in self.stock_positions else 0
            want = target_shares[ticker]
            buy_qty = want - cur
            if buy_qty <= 0:
                continue
            if cur > 0 and buy_qty * px < min_trade_notional:
                continue
            affordable = self.max_affordable_shares(px)
            buy_qty = min(buy_qty, affordable)
            if buy_qty > 0:
                self.buy_stock(ticker, buy_qty, px, date)
                traded = True

        if traded:
            self.rebalance_count += 1
        return traded

    def get_equity_curve(self) -> pd.Series:
        """Return equity curve as a pandas Series."""
        if not self.equity_history:
            return pd.Series(dtype=float)
        dates, values = zip(*self.equity_history)
        return pd.Series(values, index=pd.DatetimeIndex(dates), name="NAV")


# ─────────────────────────────────────────────────────────
# Backtest Engine
# ─────────────────────────────────────────────────────────

class BacktestEngine:
    """
    Drives the simulation: iterates daily bars, handles option expiration,
    calls strategy hooks.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy: Any,
        initial_cash: float = 100_000.0,
        iv_scale: float = 1.0,
        execution_timing: str = "next_open",
        slippage_bps: float = 5.0,
        commission_bps: float = 0.0,
        min_commission: float = 0.0,
        commission_per_contract: float = 0.0,
        cash_interest_mode: str = "rfr",
        cash_interest_rate: float = 0.0,
        cash_interest_spread_bps: float = 0.0,
        delta_rebalance: bool = True,
    ):
        """
        Args:
            data: DataFrame from data.fetch_backtest_data()
            strategy: object implementing on_bar(date, data_row, portfolio, engine)
            initial_cash: starting capital
            iv_scale: VIX-to-sigma scale factor (e.g. 1.2 for higher-beta underlyings)
            execution_timing: 'next_open' | 'next_close' | 'same_close'
            slippage_bps: one-way slippage in basis points
            commission_bps: one-way proportional stock commission in basis points
            min_commission: minimum stock commission per trade
            commission_per_contract: option commission per contract
            cash_interest_mode: 'rfr' | 'fixed' | 'none'
            cash_interest_rate: annualized fixed cash yield when mode='fixed'
            cash_interest_spread_bps: annual yield drag subtracted from cash yield (e.g. ETF ER)
            delta_rebalance: when True, only trade share deltas on target-weight rebalances
        """
        if execution_timing not in VALID_EXECUTION_TIMINGS:
            raise ValueError(
                f"execution_timing must be one of {sorted(VALID_EXECUTION_TIMINGS)}"
            )
        if cash_interest_mode not in VALID_CASH_INTEREST_MODES:
            raise ValueError(
                f"cash_interest_mode must be one of {sorted(VALID_CASH_INTEREST_MODES)}"
            )

        self.data = data
        self.strategy = strategy
        self.execution_timing = execution_timing
        self.slippage_bps = max(float(slippage_bps), 0.0)
        self.commission_bps = max(float(commission_bps), 0.0)
        self.min_commission = max(float(min_commission), 0.0)
        self.commission_per_contract = max(float(commission_per_contract), 0.0)
        self.cash_interest_mode = cash_interest_mode
        self.cash_interest_rate = float(cash_interest_rate)
        self.cash_interest_spread_bps = float(cash_interest_spread_bps)
        self.delta_rebalance = bool(delta_rebalance)

        self.portfolio = Portfolio(
            initial_cash=initial_cash,
            slippage_bps=self.slippage_bps,
            commission_bps=self.commission_bps,
            min_commission=self.min_commission,
            commission_per_contract=self.commission_per_contract,
        )
        self.iv_scale = iv_scale
        self.bs = BlackScholes

        self._pending_target: Optional[Tuple[Dict[str, float], str]] = None
        self._current_bar_context: Optional[Dict[str, Any]] = None
        self.used_open_prices: bool = False
        self.used_close_fallback: bool = False
        self.pending_orders: List[Dict[str, Any]] = []

    def _effective_cash_rate(self, rfr: float) -> float:
        if self.cash_interest_mode == "none":
            return 0.0
        base = self.cash_interest_rate if self.cash_interest_mode == "fixed" else float(rfr)
        return max(base - self.cash_interest_spread_bps / 10_000.0, 0.0)

    def submit_target_weights(
        self,
        target_weights: Dict[str, float],
        reason: str = "",
    ) -> None:
        """Submit desired portfolio weights according to execution_timing."""
        normalized = {str(k): float(v) for k, v in target_weights.items()}
        if self.execution_timing == "same_close":
            if self._current_bar_context is None:
                return
            ctx = self._current_bar_context
            self.portfolio.rebalance_to_weights(
                normalized,
                prices=ctx["prices"],
                date=ctx["date"],
                rfr=ctx["rfr"],
                sigma_map=ctx["sigma_map"],
                delta_only=self.delta_rebalance,
            )
            return
        self._pending_target = (normalized, reason)

    def execution_metadata(self) -> Dict[str, Any]:
        if self.execution_timing == "same_close":
            price_source = "same_close"
        elif self.execution_timing == "next_close":
            price_source = "next_close"
        elif self.used_open_prices and not self.used_close_fallback:
            price_source = "open"
        elif self.used_open_prices and self.used_close_fallback:
            price_source = "open_with_close_fallback"
        else:
            price_source = "close_fallback"
        return {
            "execution_timing": self.execution_timing,
            "execution_price_source": price_source,
            "slippage_bps": self.slippage_bps,
            "commission_bps": self.commission_bps,
            "cash_interest_mode": self.cash_interest_mode,
            "delta_rebalance": self.delta_rebalance,
            "pending_order_count": len(self.pending_orders),
        }

    def get_sigma(self, vix_value: float) -> float:
        """Convert current VIX to sigma parameter."""
        return BlackScholes.vix_to_sigma(vix_value, self.iv_scale)

    def run(self) -> Portfolio:
        """Execute the backtest. Returns the portfolio with full history."""
        tickers = extract_primary_tickers(self.data.columns)
        open_cols = {t: ohlc_column(t, "open") for t in tickers if ohlc_column(t, "open") in self.data.columns}
        high_cols = {t: ohlc_column(t, "high") for t in tickers if ohlc_column(t, "high") in self.data.columns}
        low_cols = {t: ohlc_column(t, "low") for t in tickers if ohlc_column(t, "low") in self.data.columns}

        prev_date: Optional[dt.date] = None
        prev_rfr: float = 0.0
        self._pending_target = None
        self.pending_orders = []

        for i, (date, row) in enumerate(self.data.iterrows()):
            current_date = date.date() if hasattr(date, "date") else date

            # Current prices
            prices = {}
            open_prices = {}
            high_prices = {}
            low_prices = {}
            for t in tickers:
                val = row.get(t)
                if pd.notna(val):
                    close_px = float(val)
                    prices[t] = close_px
                    if t in open_cols and pd.notna(row.get(open_cols[t])) and float(row.get(open_cols[t])) > 0:
                        open_prices[t] = float(row.get(open_cols[t]))
                    else:
                        open_prices[t] = close_px
                    if t in high_cols and pd.notna(row.get(high_cols[t])):
                        high_prices[t] = float(row.get(high_cols[t]))
                    if t in low_cols and pd.notna(row.get(low_cols[t])):
                        low_prices[t] = float(row.get(low_cols[t]))

            vix = float(row.get("VIX", 20.0))
            rfr = float(row.get("RFR", 0.045))
            sigma = self.get_sigma(vix)
            sigma_map = {t: sigma for t in tickers}

            # ── Accrue idle cash interest from previous trading date using causal prev_rfr ──
            if prev_date is not None:
                dt_days = (current_date - prev_date).days
                if dt_days > 0:
                    self.portfolio.accrue_cash_interest(
                        self._effective_cash_rate(prev_rfr), dt_days
                    )

            # ── Execute pending target rebalance submitted at previous bar close ──
            if self._pending_target is not None:
                target_weights, _reason = self._pending_target
                self._pending_target = None
                if self.execution_timing == "next_open":
                    exec_prices = open_prices
                    involved = {
                        t
                        for t in set(target_weights.keys()) | set(self.portfolio.stock_positions.keys())
                        if t != "CASH"
                    }
                    for t in involved:
                        if t in open_cols and pd.notna(row.get(open_cols[t])) and float(row.get(open_cols[t])) > 0:
                            self.used_open_prices = True
                        else:
                            self.used_close_fallback = True
                else:
                    exec_prices = prices
                self.portfolio.rebalance_to_weights(
                    target_weights,
                    prices=exec_prices,
                    date=current_date,
                    rfr=rfr,
                    sigma_map=sigma_map,
                    delta_only=self.delta_rebalance,
                )

            # ── Handle option expirations ──
            expired = [
                opt
                for opt in self.portfolio.option_positions
                if opt.is_expired(current_date)
            ]
            for opt in expired:
                underlying_px = prices.get(opt.ticker, 0)
                self._handle_expiration(opt, underlying_px, current_date)

            # ── Strategy hook ──
            bar_data = {
                "prices": prices,
                "open_prices": open_prices,
                "high_prices": high_prices,
                "low_prices": low_prices,
                "vix": vix,
                "rfr": rfr,
                "sigma": sigma,
                "sigma_map": sigma_map,
                "date": current_date,
                "row_index": i,
                "total_rows": len(self.data),
            }
            self._current_bar_context = bar_data
            self.strategy.on_bar(current_date, bar_data, self.portfolio, self)
            self._current_bar_context = None

            # ── Record NAV ──
            self.portfolio.record_nav(current_date, prices, rfr, sigma_map)
            prev_date = current_date
            prev_rfr = rfr

        if self._pending_target is not None:
            target_weights, reason = self._pending_target
            self.pending_orders.append({"target_weights": target_weights, "reason": reason})

        return self.portfolio

    def _handle_expiration(
        self, opt: OptionPosition, underlying_price: float, date: dt.date
    ) -> None:
        """Handle option at expiration: assign if ITM, expire worthless if OTM."""
        if opt.is_itm(underlying_price):
            # Assignment
            if opt.option_type == "call":
                if opt.is_long:
                    # Long call ITM → exercise: buy 100 shares at strike
                    self.portfolio.buy_stock(
                        opt.ticker,
                        100 * abs(opt.quantity),
                        opt.strike,
                        date,
                        apply_friction=False,
                    )
                else:
                    # Short call ITM → assigned: must sell 100 shares at strike
                    if opt.ticker in self.portfolio.stock_positions:
                        shares_to_sell = min(
                            100 * abs(opt.quantity),
                            self.portfolio.stock_positions[opt.ticker].shares,
                        )
                        self.portfolio.sell_stock(
                            opt.ticker,
                            shares_to_sell,
                            opt.strike,
                            date,
                            apply_friction=False,
                        )
                    else:
                        # Cash-settle: pay the difference
                        loss = (underlying_price - opt.strike) * 100 * abs(opt.quantity)
                        self.portfolio.cash -= loss
            else:
                # Put
                if opt.is_long:
                    # Long put ITM → exercise: sell 100 shares at strike
                    if opt.ticker in self.portfolio.stock_positions:
                        self.portfolio.sell_stock(
                            opt.ticker,
                            100 * abs(opt.quantity),
                            opt.strike,
                            date,
                            apply_friction=False,
                        )
                    else:
                        gain = (opt.strike - underlying_price) * 100 * abs(opt.quantity)
                        self.portfolio.cash += gain
                else:
                    # Short put ITM → assigned: must buy 100 shares at strike
                    self.portfolio.buy_stock(
                        opt.ticker,
                        100 * abs(opt.quantity),
                        opt.strike,
                        date,
                        apply_friction=False,
                    )

            self.trades_append_assignment(opt, underlying_price, date)
        else:
            # Expire worthless
            self.trades_append_expire(opt, date)

        # Remove from positions
        if opt in self.portfolio.option_positions:
            self.portfolio.option_positions.remove(opt)

    def trades_append_assignment(
        self, opt: OptionPosition, underlying_price: float, date: dt.date
    ) -> None:
        intrinsic = opt.intrinsic_value(underlying_price)
        pnl = (intrinsic - opt.entry_price) * opt.quantity * 100
        self.portfolio.trades.append(
            Trade(
                date=date,
                ticker=opt.ticker,
                action="ASSIGN",
                quantity=opt.quantity,
                price=intrinsic,
                pnl=pnl,
                details=f"K={opt.strike:.0f} {opt.option_type} ITM @ {underlying_price:.2f}",
            )
        )

    def trades_append_expire(self, opt: OptionPosition, date: dt.date) -> None:
        # Profitable for sellers, loss for buyers
        pnl = opt.entry_price * (-opt.quantity) * 100
        self.portfolio.trades.append(
            Trade(
                date=date,
                ticker=opt.ticker,
                action="EXPIRE",
                quantity=opt.quantity,
                price=0.0,
                pnl=pnl,
                details=f"K={opt.strike:.0f} {opt.option_type} OTM → worthless",
            )
        )
