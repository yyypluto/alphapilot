from __future__ import annotations

from fastapi.testclient import TestClient

from portfolio_ledger.api import create_app
from portfolio_ledger.models import TransactionInput
from portfolio_ledger.store import LedgerStore


def test_api_snapshot_uses_cached_prices_and_excludes_raw_email(tmp_path):
    db_path = tmp_path / "ledger.db"
    store = LedgerStore(db_path)
    try:
        store.add_raw_import(
            source_type="gmail",
            source_id="secret-message-id",
            raw_text="raw broker email with account 123456789",
            parsed={"ok": True},
            broker="Schwab",
            account="...9958",
        )
        store.upsert_transaction(TransactionInput("schwab", "...9958", "2026-01-01", "NVDA", "BUY", 2, 100))
        store.upsert_market_price(
            ticker="NVDA",
            as_of_date="2026-05-15",
            price=125.0,
            provider="fixture",
            fetched_at="2026-05-15T10:00:00+00:00",
        )
    finally:
        store.close()

    client = TestClient(create_app(db_path))
    response = client.get("/api/portfolio/snapshot")
    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["total_market_value"] == 250.0

    serialized = response.text
    assert "raw broker email with account" not in serialized
    assert "123456789" not in serialized


def test_api_transactions_are_sanitized(tmp_path):
    db_path = tmp_path / "ledger.db"
    store = LedgerStore(db_path)
    try:
        store.upsert_transaction(
            TransactionInput(
                "schwab",
                "...9958",
                "2026-01-01",
                "AEP",
                "BUY",
                1,
                100,
                source_id="gmail-message-id",
            )
        )
    finally:
        store.close()

    client = TestClient(create_app(db_path))
    response = client.get("/api/transactions?ticker=AEP")
    assert response.status_code == 200
    row = response.json()["transactions"][0]
    assert row["ticker"] == "AEP"
    assert "source_hash" not in row
    assert "source_id" not in row


def test_api_levels_defaults_to_open_holding_tickers(tmp_path, monkeypatch):
    db_path = tmp_path / "ledger.db"
    store = LedgerStore(db_path)
    try:
        store.upsert_transaction(TransactionInput("schwab", "...9958", "2026-01-01", "MU", "BUY", 2, 100))
    finally:
        store.close()

    captured = {}

    def fake_levels(tickers, **kwargs):
        captured["tickers"] = tickers
        captured.update(kwargs)
        return {"schema_version": "price-levels.v1", "status": "ok", "results": []}

    monkeypatch.setattr("portfolio_ledger.api.calculate_portfolio_levels", fake_levels)
    client = TestClient(create_app(db_path))
    response = client.get("/api/market/levels")

    assert response.status_code == 200
    assert captured["tickers"] == ["MU"]
    assert captured["cache_policy"] == "only"


def test_api_levels_refresh_uses_only_explicit_tickers(tmp_path, monkeypatch):
    captured = {}

    def fake_levels(tickers, **kwargs):
        captured["tickers"] = tickers
        captured.update(kwargs)
        return {"schema_version": "price-levels.v1", "status": "ok", "results": []}

    monkeypatch.setattr("portfolio_ledger.api.calculate_portfolio_levels", fake_levels)
    client = TestClient(create_app(tmp_path / "ledger.db"))
    response = client.post("/api/market/levels/refresh", json={"tickers": ["MU", "NVDA"]})

    assert response.status_code == 200
    assert captured["tickers"] == ["MU", "NVDA"]
    assert captured["cache_policy"] == "refresh"


def test_api_levels_rejects_invalid_ticker_without_starting_calculator(tmp_path):
    client = TestClient(create_app(tmp_path / "ledger.db"))
    response = client.get("/api/market/levels?ticker=MU%3Bcat")
    assert response.status_code == 422
    assert "invalid ticker" in response.json()["detail"]
