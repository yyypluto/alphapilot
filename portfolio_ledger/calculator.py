from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Any
import re


OPTION_SYMBOL_RE = re.compile(r"^([A-Z][A-Z0-9.\-]*)\s+(\d{2}/\d{2}/\d{4})\s+(\d+(?:\.\d+)?)\s+([CP])$")


def compute_positions(transactions: list[dict[str, Any]], *, as_of: str | None = None) -> list[dict[str, Any]]:
    """Compute current positions and realized P&L using average-cost accounting.

    This is for personal review, not tax reporting. Brokerage statements remain
    the source of truth for official tax lots.
    """
    state: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "broker": "",
            "account": "",
            "ticker": "",
            "currency": "USD",
            "quantity": 0.0,
            "cost_basis": 0.0,
            "realized_pnl": 0.0,
            "dividends": 0.0,
            "interest": 0.0,
            "fees": 0.0,
            "buy_amount": 0.0,
            "sell_amount": 0.0,
            "trade_count": 0,
            "last_trade_date": "",
        }
    )
    sorted_transactions = sorted(
        transactions,
        key=lambda tx: (
            str(tx.get("trade_date") or ""),
            str(tx.get("created_at") or ""),
            int(tx.get("_rowid") or 0),
            str(tx.get("id") or ""),
        ),
    )
    for tx in sorted_transactions:
        action = str(tx.get("action") or "").upper()
        ticker = str(tx.get("ticker") or "").upper()
        account = str(tx.get("account") or "default")
        broker = str(tx.get("broker") or "manual")
        currency = str(tx.get("currency") or "USD").upper()
        if not ticker and action not in {"INTEREST", "FEE", "DEPOSIT", "WITHDRAWAL", "TAX", "TRANSFER"}:
            continue
        key = (broker, account, ticker or "__CASH__")
        row = state[key]
        row.update({"broker": broker, "account": account, "ticker": ticker or "__CASH__", "currency": currency})
        quantity = float(tx.get("quantity") or 0)
        price = float(tx.get("price") or 0)
        fees = float(tx.get("fees") or 0)
        amount = float(tx.get("amount") or 0)
        gross = _trade_gross(ticker, quantity, price, amount)
        trade_date = str(tx.get("trade_date") or "")
        row["last_trade_date"] = max(row["last_trade_date"], trade_date)

        if action == "BUY":
            row["quantity"] += quantity
            row["cost_basis"] += gross + fees
            row["buy_amount"] += gross + fees
            row["fees"] += fees
            row["trade_count"] += 1
        elif action == "SELL":
            avg_cost = row["cost_basis"] / row["quantity"] if row["quantity"] else 0.0
            closed_cost = min(quantity, row["quantity"]) * avg_cost
            proceeds = gross - fees
            row["quantity"] -= quantity
            row["cost_basis"] -= closed_cost
            row["realized_pnl"] += proceeds - closed_cost
            row["sell_amount"] += proceeds
            row["fees"] += fees
            row["trade_count"] += 1
            if abs(row["quantity"]) < 1e-9:
                row["quantity"] = 0.0
                row["cost_basis"] = 0.0
        elif action == "DIVIDEND":
            row["dividends"] += amount or gross
        elif action == "INTEREST":
            row["interest"] += amount or gross
        elif action in {"FEE", "TAX"}:
            row["fees"] += abs(amount or gross or fees)

    _expire_short_options(state, as_of=as_of)

    positions: list[dict[str, Any]] = []
    for row in state.values():
        if row["ticker"] == "__CASH__" and not any(row[k] for k in ("dividends", "interest", "fees")):
            continue
        avg_cost = row["cost_basis"] / row["quantity"] if row["quantity"] else 0.0
        positions.append(
            {
                **row,
                "avg_cost": avg_cost,
                "open": abs(row["quantity"]) > 1e-9,
            }
        )
    return sorted(positions, key=lambda item: (item["account"], item["ticker"]))


def _trade_gross(ticker: str, quantity: float, price: float, amount: float) -> float:
    if quantity and price:
        multiplier = 100.0 if _option_contract(ticker) else 1.0
        return quantity * price * multiplier
    return amount


def _expire_short_options(
    state: dict[tuple[str, str, str], dict[str, Any]],
    *,
    as_of: str | None,
) -> None:
    as_of_date = _parse_iso_date(as_of) if as_of else date.today()
    for row in state.values():
        contract = _option_contract(str(row.get("ticker") or ""))
        if not contract or float(row.get("quantity") or 0) >= 0:
            continue
        expiration = _parse_option_expiration(contract["expiration"])
        if expiration > as_of_date:
            continue
        row["expired"] = True
        row["expired_quantity"] = abs(float(row["quantity"]))
        row["expiration_date"] = expiration.isoformat()
        row["quantity"] = 0.0
        row["cost_basis"] = 0.0
        row["last_trade_date"] = max(str(row.get("last_trade_date") or ""), expiration.isoformat())


def _option_contract(ticker: str) -> dict[str, str] | None:
    match = OPTION_SYMBOL_RE.match(ticker.strip().upper())
    if not match:
        return None
    underlying, expiration, strike, option_type = match.groups()
    return {"underlying": underlying, "expiration": expiration, "strike": strike, "type": option_type}


def _parse_option_expiration(value: str) -> date:
    return datetime.strptime(value, "%m/%d/%Y").date()


def _parse_iso_date(value: str | None) -> date:
    if not value:
        return date.today()
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def apply_prices(positions: list[dict[str, Any]], price_map: dict[str, float] | None = None) -> list[dict[str, Any]]:
    price_map = {key.upper(): float(value) for key, value in (price_map or {}).items()}
    enriched: list[dict[str, Any]] = []
    for row in positions:
        ticker = str(row.get("ticker") or "").upper()
        price = price_map.get(ticker, 0.0)
        market_value = float(row.get("quantity") or 0) * price
        unrealized_pnl = market_value - float(row.get("cost_basis") or 0) if price else 0.0
        pnl_pct = unrealized_pnl / float(row.get("cost_basis") or 0) * 100 if price and row.get("cost_basis") else 0.0
        enriched.append(
            {
                **row,
                "last_price": price,
                "market_value": market_value,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pnl_pct": pnl_pct,
                "total_pnl": unrealized_pnl + float(row.get("realized_pnl") or 0) + float(row.get("dividends") or 0),
            }
        )
    return enriched


def summarize_positions(positions: list[dict[str, Any]]) -> dict[str, Any]:
    total_cost = sum(float(row.get("cost_basis") or 0) for row in positions if row.get("open"))
    total_value = sum(float(row.get("market_value") or 0) for row in positions if row.get("open"))
    realized = sum(float(row.get("realized_pnl") or 0) for row in positions)
    dividends = sum(float(row.get("dividends") or 0) for row in positions)
    unrealized = total_value - total_cost if total_value else sum(float(row.get("unrealized_pnl") or 0) for row in positions)
    return {
        "open_position_count": sum(1 for row in positions if row.get("open")),
        "total_cost": total_cost,
        "total_market_value": total_value,
        "unrealized_pnl": unrealized,
        "realized_pnl": realized,
        "dividends": dividends,
        "total_pnl": unrealized + realized + dividends,
    }
