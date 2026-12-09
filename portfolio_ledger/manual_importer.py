from __future__ import annotations

from datetime import date
from pathlib import Path
import csv
import re

from .models import AssetSnapshotInput, TransactionInput
from .store import LedgerStore


def import_transactions_csv(store: LedgerStore, path: str | Path, *, default_account: str = "manual") -> int:
    source = Path(path).expanduser()
    count = 0
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            action = (row.get("action") or row.get("type") or "").upper().strip()
            ticker = (row.get("ticker") or row.get("symbol") or "").upper().strip()
            if not action:
                continue
            tx = TransactionInput(
                broker=row.get("broker", "manual"),
                account=row.get("account", default_account),
                trade_date=row.get("trade_date") or row.get("date") or date.today().isoformat(),
                settle_date=row.get("settle_date", ""),
                ticker=ticker,
                action=action,
                quantity=_float(row.get("quantity")),
                price=_float(row.get("price")),
                fees=_float(row.get("fees")),
                amount=_float(row.get("amount")),
                currency=row.get("currency", "USD"),
                source_type="manual-csv",
                source_id=str(source),
                confidence=1.0,
                notes=row.get("notes", ""),
            )
            store.upsert_transaction(tx)
            count += 1
    return count


def import_holdings_yaml_snapshot(
    store: LedgerStore,
    path: str | Path,
    *,
    default_broker: str = "manual",
    default_account: str = "current",
) -> int:
    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8")
    snapshot_date = _extract_created_date(text) or date.today().isoformat()
    records = _parse_holdings_yaml(text)
    count = 0
    for record in records:
        snapshot = AssetSnapshotInput(
            snapshot_date=snapshot_date,
            broker=default_broker,
            account=default_account,
            ticker=record["ticker"],
            quantity=float(record.get("quantity") or 0),
            asset_type=record.get("asset_type", "stock"),
            currency=record.get("currency", "USD"),
            source_type="holdings-yaml",
            source_id=str(source),
            notes="Imported current-position snapshot; cost basis requires transactions or manual input.",
        )
        store.insert_asset_snapshot(snapshot)
        count += 1
    return count


def _parse_holdings_yaml(text: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        match = re.match(r"-\s*ticker:\s*['\"]?([A-Za-z0-9._-]+)", stripped)
        if match:
            if current and current.get("ticker"):
                records.append(current)
            current = {"ticker": match.group(1).upper()}
            continue
        if current is None or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        if key in {"quantity", "asset_type", "currency", "market"}:
            current[key] = value.strip().strip('"').strip("'")
    if current and current.get("ticker"):
        records.append(current)
    return records


def _extract_created_date(text: str) -> str:
    match = re.search(r"Created:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", text)
    return match.group(1) if match else ""


def _float(value: object) -> float:
    if value is None:
        return 0.0
    text = str(value).replace(",", "").replace("$", "").strip()
    if not text:
        return 0.0
    return float(text)
