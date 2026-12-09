from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from .models import now_iso
from .store import LedgerStore


def build_ai_portfolio_snapshot(store: LedgerStore, price_map: dict[str, float] | None = None) -> dict[str, Any]:
    positions = store.positions(price_map)
    return {
        "schema": "personal-portfolio-ledger-snapshot.v1",
        "generated_at": now_iso(),
        "privacy_boundary": "Use this compact snapshot for AI analysis; do not expose raw broker emails or full local databases.",
        "db_path": str(store.db_path),
        "summary": store.summary(price_map),
        "positions_from_transactions": positions,
        "latest_asset_snapshot": store.latest_asset_snapshot(),
        "transaction_count": len(store.transactions()),
        "raw_import_count": len(store.raw_imports()),
    }


def write_ai_portfolio_snapshot(
    store: LedgerStore,
    output: str | Path,
    price_map: dict[str, float] | None = None,
) -> Path:
    payload = build_ai_portfolio_snapshot(store, price_map)
    target = Path(output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target
