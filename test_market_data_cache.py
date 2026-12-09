from __future__ import annotations

from portfolio_ledger.market_data import (
    MarketPrice,
    cached_price_map,
    is_priceable_ticker,
    market_status,
    refresh_market_prices,
)
from portfolio_ledger.models import TransactionInput
from portfolio_ledger.store import LedgerStore


def test_priceable_ticker_excludes_options_and_cash():
    assert is_priceable_ticker("NVDA") is True
    assert is_priceable_ticker("QLD 04/17/2026 59.50 P") is False
    assert is_priceable_ticker("__CASH__") is False


def test_refresh_market_prices_writes_cache_without_remote_fetch(tmp_path):
    store = LedgerStore(tmp_path / "ledger.db")
    try:
        store.upsert_transaction(TransactionInput("schwab", "main", "2026-01-01", "NVDA", "BUY", 2, 100))

        def fake_fetcher(tickers: list[str]) -> dict[str, MarketPrice]:
            assert tickers == ["NVDA"]
            return {"NVDA": MarketPrice("NVDA", 125.0, "2026-05-15", provider="fixture")}

        result = refresh_market_prices(store, fetcher=fake_fetcher, provider="fixture")
        assert result["requested_tickers"] == ["NVDA"]
        assert result["failures"] == {}
        assert cached_price_map(store) == {"NVDA": 125.0}

        status = market_status(store)
        assert status["counts"]["ok"] == 1
        assert status["tickers"][0]["ticker"] == "NVDA"
        assert status["tickers"][0]["price"] == 125.0
    finally:
        store.close()


def test_market_status_marks_missing_cache(tmp_path):
    store = LedgerStore(tmp_path / "ledger.db")
    try:
        store.upsert_transaction(TransactionInput("schwab", "main", "2026-01-01", "GOOG", "BUY", 1, 100))
        status = market_status(store)
        assert status["counts"]["missing"] == 1
        assert status["tickers"][0]["status"] == "missing"
    finally:
        store.close()
