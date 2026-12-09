from __future__ import annotations

import portfolio_ledger_ui as ledger_ui
from portfolio_ledger.models import TransactionInput
from portfolio_ledger.store import LedgerStore


def test_priced_snapshot_reads_sqlite_cache_without_remote_fetch(monkeypatch, tmp_path):
    store = LedgerStore(tmp_path / "ledger.db")
    try:
        store.upsert_transaction(
            TransactionInput("schwab", "main", "2026-01-01", "NVDA", "BUY", 2, 100)
        )
        store.upsert_market_price(
            ticker="NVDA",
            as_of_date="2026-08-05",
            price=125.0,
            provider="fixture",
        )

        monkeypatch.setattr(ledger_ui.st, "session_state", {})

        def unexpected_remote_fetch(*_args, **_kwargs):
            raise AssertionError("opening the portfolio page must not fetch remote prices")

        monkeypatch.setattr(ledger_ui, "_fetch_prices", unexpected_remote_fetch)
        snapshot = ledger_ui._priced_snapshot(store)

        position = snapshot["positions_from_transactions"][0]
        assert position["ticker"] == "NVDA"
        assert position["last_price"] == 125.0
    finally:
        store.close()


def test_market_cache_caption_reports_coverage_and_price_date():
    status = {
        "counts": {"ok": 1, "stale": 1, "missing": 1, "total": 3},
        "tickers": [
            {"as_of_date": "2026-08-04"},
            {"as_of_date": "2026-08-05"},
            {"as_of_date": ""},
        ],
    }

    caption = ledger_ui._market_cache_caption(status)

    assert "覆盖 2/3" in caption
    assert "新鲜 1" in caption
    assert "过期 1" in caption
    assert "缺失 1" in caption
    assert "价格日 2026-08-05" in caption
    assert "仅点击刷新时联网" in caption
