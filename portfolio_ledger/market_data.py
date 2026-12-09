from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable

from .models import now_iso
from .store import LedgerStore


DEFAULT_STALE_AFTER_HOURS = 18


@dataclass(frozen=True)
class MarketPrice:
    ticker: str
    price: float
    as_of_date: str
    provider: str = "yfinance"
    currency: str = "USD"
    raw_symbol: str = ""
    source_status: str = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)

    def normalized(self) -> dict[str, Any]:
        data = asdict(self)
        data["ticker"] = self.ticker.upper().strip()
        data["price"] = float(self.price)
        data["as_of_date"] = self.as_of_date[:10]
        data["provider"] = self.provider.lower().strip() or "unknown"
        data["currency"] = self.currency.upper().strip() or "USD"
        data["raw_symbol"] = self.raw_symbol or data["ticker"]
        return data


MarketFetcher = Callable[[list[str]], dict[str, MarketPrice]]


def is_priceable_ticker(ticker: str) -> bool:
    value = ticker.upper().strip()
    if not value or value.startswith("__"):
        return False
    if " " in value:
        return False
    return any(char.isalpha() for char in value)


def portfolio_tickers(store: LedgerStore) -> list[str]:
    tickers = {
        str(row.get("ticker") or "").upper().strip()
        for row in store.positions()
        if row.get("open")
    }
    tickers.update(
        str(row.get("ticker") or "").upper().strip()
        for row in store.latest_asset_snapshot()
        if float(row.get("quantity") or 0)
    )
    return sorted(ticker for ticker in tickers if is_priceable_ticker(ticker))


def cached_price_map(store: LedgerStore, tickers: Iterable[str] | None = None) -> dict[str, float]:
    rows = store.latest_market_prices(_normalize_tickers(tickers) if tickers else None)
    return {ticker: float(row["price"]) for ticker, row in rows.items()}


def market_status(
    store: LedgerStore,
    tickers: Iterable[str] | None = None,
    *,
    stale_after_hours: int = DEFAULT_STALE_AFTER_HOURS,
) -> dict[str, Any]:
    target_tickers = _normalize_tickers(tickers) or portfolio_tickers(store)
    rows = store.latest_market_prices(target_tickers)
    generated_at = now_iso()
    items = []
    for ticker in target_tickers:
        row = rows.get(ticker)
        if not row:
            items.append(
                {
                    "ticker": ticker,
                    "status": "missing",
                    "price": None,
                    "as_of_date": "",
                    "fetched_at": "",
                    "provider": "",
                    "age_hours": None,
                }
            )
            continue
        age_hours = _age_hours(str(row.get("fetched_at") or generated_at))
        status = "ok" if age_hours is not None and age_hours <= stale_after_hours else "stale"
        if row.get("source_status") and row["source_status"] != "ok":
            status = str(row["source_status"])
        items.append(
            {
                "ticker": ticker,
                "status": status,
                "price": float(row["price"]),
                "as_of_date": row.get("as_of_date", ""),
                "fetched_at": row.get("fetched_at", ""),
                "provider": row.get("provider", ""),
                "currency": row.get("currency", "USD"),
                "age_hours": age_hours,
            }
        )
    return {
        "generated_at": generated_at,
        "stale_after_hours": stale_after_hours,
        "tickers": items,
        "counts": {
            "ok": sum(1 for item in items if item["status"] == "ok"),
            "stale": sum(1 for item in items if item["status"] == "stale"),
            "missing": sum(1 for item in items if item["status"] == "missing"),
            "total": len(items),
        },
        "recent_refresh_runs": store.market_refresh_runs(limit=5),
    }


def refresh_market_prices(
    store: LedgerStore,
    tickers: Iterable[str] | None = None,
    *,
    provider: str = "yfinance",
    fetcher: MarketFetcher | None = None,
) -> dict[str, Any]:
    target_tickers = _normalize_tickers(tickers) or portfolio_tickers(store)
    started_at = now_iso()
    if not target_tickers:
        run_id = store.add_market_refresh_run(
            provider=provider,
            requested_tickers=[],
            success_count=0,
            failure_count=0,
            started_at=started_at,
            finished_at=now_iso(),
        )
        return {"run_id": run_id, "requested_tickers": [], "prices": {}, "failures": {}}

    fetch = fetcher or fetch_yfinance_prices
    prices: dict[str, MarketPrice] = {}
    failures: dict[str, str] = {}
    try:
        prices = fetch(target_tickers)
    except Exception as exc:  # pragma: no cover - provider/network protection
        failures = {ticker: str(exc) for ticker in target_tickers}

    fetched_at = now_iso()
    stored: dict[str, dict[str, Any]] = {}
    for ticker, price in prices.items():
        normalized = price.normalized()
        store.upsert_market_price(**normalized, fetched_at=fetched_at)
        stored[normalized["ticker"]] = normalized
    for ticker in target_tickers:
        if ticker not in stored and ticker not in failures:
            failures[ticker] = "provider returned no price"

    run_id = store.add_market_refresh_run(
        provider=provider,
        requested_tickers=target_tickers,
        success_count=len(stored),
        failure_count=len(failures),
        errors=failures,
        started_at=started_at,
        finished_at=fetched_at,
    )
    return {
        "run_id": run_id,
        "provider": provider,
        "requested_tickers": target_tickers,
        "prices": stored,
        "failures": failures,
        "fetched_at": fetched_at,
    }


def fetch_yfinance_prices(tickers: list[str]) -> dict[str, MarketPrice]:
    import yfinance as yf

    prices: dict[str, MarketPrice] = {}
    try:
        history = yf.download(
            " ".join(tickers),
            period="5d",
            interval="1d",
            auto_adjust=False,
            group_by="ticker",
            progress=False,
            threads=True,
        )
    except Exception:  # pragma: no cover - network/provider fallback
        history = None
    if history is not None:
        for ticker in tickers:
            price = _market_price_from_history(history, ticker, provider="yfinance")
            if price:
                prices[ticker] = price

    for ticker in [ticker for ticker in tickers if ticker not in prices]:
        try:
            history = yf.Ticker(ticker).history(period="5d", interval="1d", auto_adjust=False)
        except Exception:  # pragma: no cover - network/provider fallback
            continue
        price = _market_price_from_history(history, ticker, provider="yfinance")
        if price:
            prices[ticker] = price
    return prices


def _market_price_from_history(history: Any, ticker: str, *, provider: str) -> MarketPrice | None:
    close = _close_series(history, ticker)
    if close is None:
        return None
    close = close.dropna()
    if close.empty:
        return None
    last_index = close.index[-1]
    as_of_date = getattr(last_index, "date", lambda: last_index)()
    return MarketPrice(
        ticker=ticker,
        price=float(close.iloc[-1]),
        as_of_date=str(as_of_date)[:10],
        provider=provider,
        raw_symbol=ticker,
        metadata={"rows": int(len(close)), "quote_type": "delayed_or_last_close"},
    )


def _close_series(history: Any, ticker: str) -> Any | None:
    if history is None or getattr(history, "empty", True):
        return None
    columns = getattr(history, "columns", [])
    if "Close" in columns:
        return history["Close"]
    if hasattr(columns, "nlevels") and columns.nlevels == 2:
        candidates = [
            ("Close", ticker),
            (ticker, "Close"),
        ]
        for candidate in candidates:
            if candidate in columns:
                return history[candidate]
        if history.empty or "Close" not in history:
            return None
    return None


def build_portfolio_report(
    store: LedgerStore,
    *,
    stale_after_hours: int = DEFAULT_STALE_AFTER_HOURS,
) -> dict[str, Any]:
    tickers = portfolio_tickers(store)
    price_map = cached_price_map(store, tickers)
    positions = store.positions(price_map)
    open_positions = [row for row in positions if row.get("open")]
    total_value = sum(float(row.get("market_value") or 0) for row in open_positions)
    status = market_status(store, tickers, stale_after_hours=stale_after_hours)
    for row in open_positions:
        row["weight"] = float(row.get("market_value") or 0) / total_value if total_value else 0.0

    realized_positions = [
        row for row in positions
        if float(row.get("realized_pnl") or 0) or float(row.get("dividends") or 0) or row.get("expired")
    ]
    concentration = sorted(
        [
            {
                "ticker": row.get("ticker", ""),
                "market_value": float(row.get("market_value") or 0),
                "weight": row.get("weight", 0.0),
            }
            for row in open_positions
        ],
        key=lambda item: item["market_value"],
        reverse=True,
    )
    return {
        "generated_at": now_iso(),
        "summary": store.summary(price_map),
        "market_status": status,
        "open_positions": open_positions,
        "realized_positions": realized_positions,
        "allocation": {
            "top_positions": concentration[:10],
            "top_1_weight": sum(item["weight"] for item in concentration[:1]),
            "top_3_weight": sum(item["weight"] for item in concentration[:3]),
            "top_5_weight": sum(item["weight"] for item in concentration[:5]),
        },
        "data_health": {
            "transaction_count": len(store.transactions()),
            "raw_import_count": len(store.raw_imports()),
            "asset_snapshot_count": len(store.latest_asset_snapshot()),
            "missing_price_count": status["counts"]["missing"],
            "stale_price_count": status["counts"]["stale"],
            "cache_read_policy": "local-cache-first",
        },
    }


def _normalize_tickers(tickers: Iterable[str] | None) -> list[str]:
    if not tickers:
        return []
    return sorted({ticker.upper().strip() for ticker in tickers if is_priceable_ticker(str(ticker))})


def _age_hours(value: str) -> float | None:
    try:
        fetched = datetime.fromisoformat(value)
    except ValueError:
        return None
    if fetched.tzinfo is None:
        fetched = fetched.astimezone()
    return (datetime.now().astimezone() - fetched).total_seconds() / 3600
