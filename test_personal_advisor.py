from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from personal_advisor.adapters import AdvisorConfig, _ai_status, _read_ashare, _read_backtests, _read_ledger, load_advisor_overview


def _create_ledger(path: Path, *, include_unpriced: bool = False) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE transactions (
          id TEXT PRIMARY KEY, broker TEXT, account TEXT, trade_date TEXT,
          settle_date TEXT, ticker TEXT, action TEXT, quantity REAL,
          price REAL, fees REAL, amount REAL, currency TEXT, source_type TEXT,
          source_id TEXT, source_hash TEXT, confidence REAL, notes TEXT, created_at TEXT
        );
        CREATE TABLE market_prices (
          id TEXT PRIMARY KEY, ticker TEXT, as_of_date TEXT, price REAL,
          currency TEXT, provider TEXT, raw_symbol TEXT, fetched_at TEXT,
          source_status TEXT, metadata_json TEXT
        );
        """
    )
    rows = [
        ("tx-1", "Broker", "acct-1", "2026-10-01", "", "AAA", "BUY", 10, 100, 0, 1000, "USD", "manual", "", "h1", 1, "private", "2026-10-01T00:00:00Z")
    ]
    if include_unpriced:
        rows.append(("tx-2", "Broker", "acct-1", "2026-10-02", "", "BBB", "BUY", 5, 50, 0, 250, "USD", "manual", "", "h2", 1, "", "2026-10-02T00:00:00Z"))
    connection.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    connection.execute(
        "INSERT INTO market_prices VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("price-1", "AAA", "2026-10-08", 120, "USD", "fixture", "AAA", "2026-10-08T20:00:00Z", "ok", "{}"),
    )
    connection.commit()
    connection.close()


def _create_backtests(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE backtest_history (
          id TEXT PRIMARY KEY, strategy_name TEXT, total_return REAL, cagr REAL,
          max_drawdown REAL, sharpe_ratio REAL, created_at TEXT
        );
        INSERT INTO backtest_history VALUES ('old', 'Old', 0.1, 0.1, -0.2, 0.5, '2026-01-01');
        INSERT INTO backtest_history VALUES ('new', 'New', 0.2, 0.2, -0.1, 1.2, '2026-02-01');
        """
    )
    connection.commit()
    connection.close()


def _create_qalab(root: Path) -> None:
    snapshot_id = "a" * 64
    refs = root / "data" / "ashare" / "refs"
    snapshot = root / "data" / "ashare" / "snapshots" / snapshot_id
    decision = root / "runs" / "ashare" / "factor_batch_fixture"
    refs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    decision.mkdir(parents=True)
    (refs / "latest.json").write_text(json.dumps({"snapshot_id": snapshot_id, "manifest": f"snapshots/{snapshot_id}/manifest.json"}))
    (snapshot / "manifest.json").write_text(
        json.dumps(
            {
                "snapshot_id": snapshot_id,
                "quality": {"status": "passed"},
                "config": {"start_date": "2015-01-01", "end_date": "2024-12-31"},
            }
        )
    )
    (decision / "promotion_decision.json").write_text(
        json.dumps(
            {
                "status": "factors_promoted_no_matching_strategy",
                "promoted_factors": [{"factor_id": "low_volatility_60d_v1"}],
            }
        )
    )


def _walk_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def test_ledger_is_read_only_and_reports_complete_valuation(tmp_path):
    path = tmp_path / "ledger.db"
    _create_ledger(path)
    before = path.read_bytes()

    summary, positions, statuses = _read_ledger(path, datetime(2026, 10, 9).date())

    assert path.read_bytes() == before
    assert summary["open_position_count"] == 1
    assert summary["valuation_coverage"] == 1
    assert summary["total_market_value"] == 1200
    assert positions[0]["weight"] == 1
    assert "集中度较高" in positions[0]["flags"]
    assert [status.state for status in statuses] == ["ok", "ok"]


def test_partial_valuation_is_explicit(tmp_path):
    path = tmp_path / "ledger.db"
    _create_ledger(path, include_unpriced=True)

    summary, positions, statuses = _read_ledger(path, datetime(2026, 10, 9).date())

    assert summary["valuation_partial"] is True
    assert summary["valuation_coverage"] == 0.5
    assert summary["unrealized_pnl"] == 200
    assert next(item for item in positions if item["ticker"] == "BBB")["market_value"] is None
    assert statuses[1].state == "warning"


def test_missing_sources_degrade_without_failing(tmp_path):
    config = AdvisorConfig(
        ledger_db=tmp_path / "missing-ledger.db",
        backtest_db=tmp_path / "missing-backtests.db",
        qalab_root=tmp_path / "missing-qalab",
        dsa_root=tmp_path / "missing-dsa",
    )

    overview = load_advisor_overview(config, datetime(2026, 10, 9, tzinfo=timezone.utc))

    assert overview.positions == []
    assert {status.state for status in overview.statuses} == {"unavailable"}
    assert overview.ai_payload["portfolio"]["total_market_value"] is None


def test_backtests_are_read_in_reverse_chronological_order(tmp_path):
    path = tmp_path / "backtests.db"
    _create_backtests(path)

    rows, status = _read_backtests(path)

    assert [row["id"] for row in rows] == ["new", "old"]
    assert status.state == "ok"
    assert status.as_of == "2026-02-01"


def test_qalab_reads_promoted_factors_but_never_admits_strategy(tmp_path):
    _create_qalab(tmp_path)

    evidence, status = _read_ashare(tmp_path)

    assert status.state == "ok"
    assert evidence["promoted_factors"] == ["low_volatility_60d_v1"]
    assert evidence["strategy_admitted"] is False
    assert evidence["formal_backtest_count"] == 0


def test_ai_status_never_probes_service_and_payload_omits_private_fields(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.db"
    _create_ledger(ledger)
    config = AdvisorConfig(
        ledger_db=ledger,
        backtest_db=tmp_path / "missing.db",
        qalab_root=tmp_path / "missing-qalab",
        dsa_root=tmp_path / "dsa",
        ai_service_url="http://user:secret@127.0.0.1:8000/path?token=hidden",
    )

    status = _ai_status(config)
    overview = load_advisor_overview(config, datetime(2026, 10, 9, tzinfo=timezone.utc))

    assert status.headline == "已配置 http://127.0.0.1:8000"
    forbidden = {"account", "broker", "quantity", "transactions", "notes", "db_path", "source_id"}
    assert forbidden.isdisjoint(set(_walk_keys(overview.ai_payload)))
    assert "secret" not in json.dumps(overview.ai_payload)
