from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import sqlite3

from .calculator import apply_prices, compute_positions, summarize_positions
from .models import AssetSnapshotInput, TransactionInput, now_iso, stable_hash


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_db_path() -> Path:
    return project_root() / "data" / "portfolio_ledger.db"


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS raw_imports (
  id TEXT PRIMARY KEY,
  source_type TEXT NOT NULL,
  source_id TEXT NOT NULL DEFAULT '',
  source_hash TEXT NOT NULL UNIQUE,
  broker TEXT NOT NULL DEFAULT '',
  account TEXT NOT NULL DEFAULT '',
  raw_text TEXT NOT NULL DEFAULT '',
  parsed_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'parsed',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
  id TEXT PRIMARY KEY,
  broker TEXT NOT NULL,
  account TEXT NOT NULL,
  trade_date TEXT NOT NULL,
  settle_date TEXT NOT NULL DEFAULT '',
  ticker TEXT NOT NULL DEFAULT '',
  action TEXT NOT NULL,
  quantity REAL NOT NULL DEFAULT 0,
  price REAL NOT NULL DEFAULT 0,
  fees REAL NOT NULL DEFAULT 0,
  amount REAL NOT NULL DEFAULT 0,
  currency TEXT NOT NULL DEFAULT 'USD',
  source_type TEXT NOT NULL DEFAULT 'manual',
  source_id TEXT NOT NULL DEFAULT '',
  source_hash TEXT NOT NULL UNIQUE,
  confidence REAL NOT NULL DEFAULT 1,
  notes TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transactions_ticker ON transactions(ticker);
CREATE INDEX IF NOT EXISTS idx_transactions_account ON transactions(account);
CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(trade_date);

CREATE TABLE IF NOT EXISTS asset_snapshots (
  id TEXT PRIMARY KEY,
  snapshot_date TEXT NOT NULL,
  broker TEXT NOT NULL,
  account TEXT NOT NULL,
  ticker TEXT NOT NULL,
  quantity REAL NOT NULL DEFAULT 0,
  asset_type TEXT NOT NULL DEFAULT 'stock',
  currency TEXT NOT NULL DEFAULT 'USD',
  source_type TEXT NOT NULL DEFAULT 'manual',
  source_id TEXT NOT NULL DEFAULT '',
  source_hash TEXT NOT NULL UNIQUE,
  notes TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_asset_snapshots_ticker ON asset_snapshots(ticker);
CREATE INDEX IF NOT EXISTS idx_asset_snapshots_date ON asset_snapshots(snapshot_date);

CREATE TABLE IF NOT EXISTS market_prices (
  id TEXT PRIMARY KEY,
  ticker TEXT NOT NULL,
  as_of_date TEXT NOT NULL,
  price REAL NOT NULL,
  currency TEXT NOT NULL DEFAULT 'USD',
  provider TEXT NOT NULL,
  raw_symbol TEXT NOT NULL DEFAULT '',
  fetched_at TEXT NOT NULL,
  source_status TEXT NOT NULL DEFAULT 'ok',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  UNIQUE(ticker, as_of_date, provider)
);

CREATE INDEX IF NOT EXISTS idx_market_prices_ticker_fetched ON market_prices(ticker, fetched_at DESC);
CREATE INDEX IF NOT EXISTS idx_market_prices_ticker_date ON market_prices(ticker, as_of_date DESC);

CREATE TABLE IF NOT EXISTS market_refresh_runs (
  id TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  requested_tickers_json TEXT NOT NULL DEFAULT '[]',
  success_count INTEGER NOT NULL DEFAULT 0,
  failure_count INTEGER NOT NULL DEFAULT 0,
  stale_count INTEGER NOT NULL DEFAULT 0,
  error_json TEXT NOT NULL DEFAULT '{}',
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL
);
"""


class LedgerStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path).expanduser() if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def init(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def add_raw_import(
        self,
        *,
        source_type: str,
        source_id: str,
        raw_text: str,
        parsed: dict[str, Any],
        broker: str = "",
        account: str = "",
        status: str = "parsed",
    ) -> str:
        self.init()
        source_hash = stable_hash(source_type, source_id, raw_text)
        raw_id = f"raw_{source_hash[:16]}"
        self.conn.execute(
            """
            INSERT OR IGNORE INTO raw_imports
            (id, source_type, source_id, source_hash, broker, account, raw_text, parsed_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                raw_id,
                source_type,
                source_id,
                source_hash,
                broker,
                account,
                raw_text,
                json.dumps(parsed, ensure_ascii=False, sort_keys=True),
                status,
                now_iso(),
            ),
        )
        self.conn.commit()
        return raw_id

    def upsert_transaction(self, tx: TransactionInput) -> str:
        self.init()
        data = tx.normalized()
        columns = [
            "id",
            "broker",
            "account",
            "trade_date",
            "settle_date",
            "ticker",
            "action",
            "quantity",
            "price",
            "fees",
            "amount",
            "currency",
            "source_type",
            "source_id",
            "source_hash",
            "confidence",
            "notes",
            "created_at",
        ]
        placeholders = ", ".join("?" for _ in columns)
        self.conn.execute(
            f"INSERT OR IGNORE INTO transactions ({', '.join(columns)}) VALUES ({placeholders})",
            [data[col] for col in columns],
        )
        self.conn.commit()
        return str(data["id"])

    def insert_asset_snapshot(self, snapshot: AssetSnapshotInput) -> str:
        self.init()
        data = snapshot.normalized()
        columns = [
            "id",
            "snapshot_date",
            "broker",
            "account",
            "ticker",
            "quantity",
            "asset_type",
            "currency",
            "source_type",
            "source_id",
            "source_hash",
            "notes",
            "created_at",
        ]
        placeholders = ", ".join("?" for _ in columns)
        self.conn.execute(
            f"INSERT OR IGNORE INTO asset_snapshots ({', '.join(columns)}) VALUES ({placeholders})",
            [data[col] for col in columns],
        )
        self.conn.commit()
        return str(data["id"])

    def transactions(self) -> list[dict[str, Any]]:
        self.init()
        rows = self.conn.execute("SELECT rowid AS _rowid, * FROM transactions ORDER BY trade_date, created_at, rowid").fetchall()
        return [dict(row) for row in rows]

    def raw_imports(self) -> list[dict[str, Any]]:
        self.init()
        rows = self.conn.execute("SELECT * FROM raw_imports ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]

    def asset_snapshots(self) -> list[dict[str, Any]]:
        self.init()
        rows = self.conn.execute("SELECT * FROM asset_snapshots ORDER BY snapshot_date DESC, account, ticker").fetchall()
        return [dict(row) for row in rows]

    def latest_asset_snapshot(self) -> list[dict[str, Any]]:
        self.init()
        row = self.conn.execute("SELECT MAX(snapshot_date) AS latest FROM asset_snapshots").fetchone()
        latest = row["latest"] if row else None
        if not latest:
            return []
        rows = self.conn.execute(
            "SELECT * FROM asset_snapshots WHERE snapshot_date = ? ORDER BY account, ticker",
            (latest,),
        ).fetchall()
        return [dict(item) for item in rows]

    def upsert_market_price(
        self,
        *,
        ticker: str,
        as_of_date: str,
        price: float,
        provider: str,
        fetched_at: str | None = None,
        currency: str = "USD",
        raw_symbol: str = "",
        source_status: str = "ok",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        self.init()
        normalized_ticker = ticker.upper().strip()
        normalized_provider = provider.lower().strip() or "unknown"
        price_id = f"price_{stable_hash(normalized_ticker, as_of_date[:10], normalized_provider)[:18]}"
        payload = (
            price_id,
            normalized_ticker,
            as_of_date[:10],
            float(price),
            currency.upper().strip() or "USD",
            normalized_provider,
            raw_symbol or normalized_ticker,
            fetched_at or now_iso(),
            source_status,
            json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True),
        )
        self.conn.execute(
            """
            INSERT INTO market_prices
            (id, ticker, as_of_date, price, currency, provider, raw_symbol, fetched_at, source_status, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, as_of_date, provider) DO UPDATE SET
              price = excluded.price,
              currency = excluded.currency,
              raw_symbol = excluded.raw_symbol,
              fetched_at = excluded.fetched_at,
              source_status = excluded.source_status,
              metadata_json = excluded.metadata_json
            """,
            payload,
        )
        self.conn.commit()
        return price_id

    def latest_market_prices(self, tickers: list[str] | tuple[str, ...] | set[str] | None = None) -> dict[str, dict[str, Any]]:
        self.init()
        requested = {ticker.upper().strip() for ticker in (tickers or []) if str(ticker).strip()}
        if requested:
            placeholders = ", ".join("?" for _ in requested)
            rows = self.conn.execute(
                f"""
                SELECT * FROM market_prices
                WHERE ticker IN ({placeholders})
                ORDER BY ticker, fetched_at DESC, as_of_date DESC
                """,
                sorted(requested),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM market_prices
                ORDER BY ticker, fetched_at DESC, as_of_date DESC
                """
            ).fetchall()
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            data = dict(row)
            ticker = data["ticker"]
            if ticker in latest:
                continue
            try:
                data["metadata"] = json.loads(data.pop("metadata_json") or "{}")
            except json.JSONDecodeError:
                data["metadata"] = {}
            latest[ticker] = data
        return latest

    def add_market_refresh_run(
        self,
        *,
        provider: str,
        requested_tickers: list[str],
        success_count: int,
        failure_count: int,
        stale_count: int = 0,
        errors: dict[str, Any] | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> str:
        self.init()
        finished = finished_at or now_iso()
        run_id = f"refresh_{stable_hash(provider, requested_tickers, started_at, finished)[:18]}"
        self.conn.execute(
            """
            INSERT INTO market_refresh_runs
            (id, provider, requested_tickers_json, success_count, failure_count, stale_count, error_json, started_at, finished_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                provider.lower().strip() or "unknown",
                json.dumps(requested_tickers, ensure_ascii=False),
                int(success_count),
                int(failure_count),
                int(stale_count),
                json.dumps(errors or {}, ensure_ascii=False, sort_keys=True),
                started_at or finished,
                finished,
            ),
        )
        self.conn.commit()
        return run_id

    def market_refresh_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        self.init()
        rows = self.conn.execute(
            """
            SELECT * FROM market_refresh_runs
            ORDER BY finished_at DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            try:
                data["requested_tickers"] = json.loads(data.pop("requested_tickers_json") or "[]")
            except json.JSONDecodeError:
                data["requested_tickers"] = []
            try:
                data["errors"] = json.loads(data.pop("error_json") or "{}")
            except json.JSONDecodeError:
                data["errors"] = {}
            results.append(data)
        return results

    def positions(self, price_map: dict[str, float] | None = None) -> list[dict[str, Any]]:
        return apply_prices(compute_positions(self.transactions()), price_map)

    def summary(self, price_map: dict[str, float] | None = None) -> dict[str, Any]:
        return summarize_positions(self.positions(price_map))
