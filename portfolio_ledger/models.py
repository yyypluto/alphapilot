from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any
import hashlib
import json
import uuid


TRADE_ACTIONS = {"BUY", "SELL"}
CASH_ACTIONS = {"DIVIDEND", "INTEREST", "FEE", "DEPOSIT", "WITHDRAWAL", "TAX", "TRANSFER"}
SUPPORTED_ACTIONS = TRADE_ACTIONS | CASH_ACTIONS


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def today_iso() -> str:
    return date.today().isoformat()


def stable_hash(*parts: object) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class TransactionInput:
    broker: str
    account: str
    trade_date: str
    ticker: str
    action: str
    quantity: float = 0.0
    price: float = 0.0
    fees: float = 0.0
    amount: float = 0.0
    currency: str = "USD"
    settle_date: str = ""
    source_type: str = "manual"
    source_id: str = ""
    source_hash: str = ""
    confidence: float = 1.0
    notes: str = ""

    def normalized(self) -> dict[str, Any]:
        action = self.action.upper().strip()
        if action not in SUPPORTED_ACTIONS:
            raise ValueError(f"unsupported action: {self.action}")
        ticker = self.ticker.upper().strip()
        if action in TRADE_ACTIONS and not ticker:
            raise ValueError("trade transaction requires ticker")
        source_hash = self.source_hash or stable_hash(
            self.broker,
            self.account,
            self.trade_date,
            ticker,
            action,
            self.quantity,
            self.price,
            self.fees,
            self.amount,
            self.source_type,
            self.source_id,
        )
        data = asdict(self)
        data.update(
            {
                "id": new_id("tx"),
                "broker": self.broker.strip() or "manual",
                "account": self.account.strip() or "default",
                "trade_date": self.trade_date[:10],
                "settle_date": self.settle_date[:10] if self.settle_date else "",
                "ticker": ticker,
                "action": action,
                "quantity": float(self.quantity or 0),
                "price": float(self.price or 0),
                "fees": float(self.fees or 0),
                "amount": float(self.amount or 0),
                "currency": self.currency.strip().upper() or "USD",
                "source_hash": source_hash,
                "confidence": max(0.0, min(1.0, float(self.confidence))),
                "created_at": now_iso(),
            }
        )
        return data


@dataclass(frozen=True)
class AssetSnapshotInput:
    snapshot_date: str
    broker: str
    account: str
    ticker: str
    quantity: float
    asset_type: str = "stock"
    currency: str = "USD"
    source_type: str = "manual"
    source_id: str = ""
    notes: str = ""

    def normalized(self) -> dict[str, Any]:
        ticker = self.ticker.upper().strip()
        if not ticker:
            raise ValueError("asset snapshot requires ticker")
        source_hash = stable_hash(
            self.snapshot_date,
            self.broker,
            self.account,
            ticker,
            self.quantity,
            self.asset_type,
            self.currency,
            self.source_type,
            self.source_id,
        )
        data = asdict(self)
        data.update(
            {
                "id": new_id("snap"),
                "snapshot_date": self.snapshot_date[:10],
                "broker": self.broker.strip() or "manual",
                "account": self.account.strip() or "default",
                "ticker": ticker,
                "quantity": float(self.quantity or 0),
                "asset_type": self.asset_type.strip().lower() or "stock",
                "currency": self.currency.strip().upper() or "USD",
                "source_hash": source_hash,
                "created_at": now_iso(),
            }
        )
        return data


@dataclass
class ParsedEmail:
    transaction: TransactionInput | None
    confidence: float
    missing_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_hash: str = ""
    transactions: list[TransactionInput] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction": asdict(self.transaction) if self.transaction else None,
            "transactions": [asdict(tx) for tx in self.transactions],
            "confidence": self.confidence,
            "missing_fields": self.missing_fields,
            "warnings": self.warnings,
            "source_hash": self.source_hash,
        }
