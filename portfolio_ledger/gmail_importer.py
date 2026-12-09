from __future__ import annotations

from datetime import date, datetime
from email import policy
from email.parser import Parser
from pathlib import Path
from typing import Iterable
import re

from .models import ParsedEmail, TransactionInput, stable_hash
from .store import LedgerStore


MONEY_RE = r"\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)"
TICKER_RE = r"([A-Z][A-Z0-9.\-]{0,9})"


def iter_email_texts(path: str | Path) -> Iterable[tuple[str, str]]:
    source = Path(path).expanduser()
    if source.is_dir():
        candidates = sorted(
            item for item in source.rglob("*") if item.is_file() and item.suffix.lower() in {".txt", ".eml", ".md"}
        )
    else:
        candidates = [source]
    for candidate in candidates:
        yield str(candidate), candidate.read_text(encoding="utf-8", errors="ignore")


def parse_schwab_trade_email(text: str, *, source_id: str = "", default_account: str = "Schwab") -> ParsedEmail:
    body = _email_body(text)
    normalized = _normalize_text(body)
    source_hash = stable_hash("gmail-schwab", source_id, normalized)
    econfirms_transactions, econfirms_warnings = _parse_econfirms_transactions(
        body,
        source_id=source_id,
        source_hash=source_hash,
        default_account=default_account,
    )
    if econfirms_transactions:
        confidence = min(tx.confidence for tx in econfirms_transactions)
        return ParsedEmail(
            econfirms_transactions[0],
            confidence,
            [],
            econfirms_warnings,
            source_hash,
            econfirms_transactions,
        )

    action = _extract_action(normalized)
    ticker = _extract_ticker(normalized)
    quantity = _extract_quantity(normalized)
    price = _extract_price(normalized)
    trade_date = _extract_trade_date(normalized) or _extract_header_date(text) or date.today().isoformat()
    amount = _extract_amount(normalized)
    fees = _extract_fees(normalized)

    missing = []
    for key, value in {"action": action, "ticker": ticker, "quantity": quantity, "price": price}.items():
        if not value:
            missing.append(key)
    confidence = (4 - len(missing)) / 4
    warnings = []
    if amount and quantity and price:
        expected = quantity * price
        if expected and abs(amount - expected) / expected > 0.05:
            warnings.append("amount differs from quantity * price by more than 5%; review broker email manually")

    tx = None
    if action and ticker and quantity is not None and price is not None:
        tx = TransactionInput(
            broker="schwab",
            account=default_account,
            trade_date=trade_date,
            ticker=ticker,
            action=action,
            quantity=quantity,
            price=price,
            fees=fees or 0.0,
            amount=amount or quantity * price,
            currency="USD",
            source_type="gmail",
            source_id=source_id,
            source_hash=source_hash,
            confidence=confidence,
            notes="Parsed from Schwab Gmail trade confirmation. Review before treating as official.",
        )
    transactions = [tx] if tx else []
    return ParsedEmail(tx, confidence, missing, warnings, source_hash, transactions)


def import_schwab_email_path(
    store: LedgerStore,
    path: str | Path,
    *,
    default_account: str = "Schwab",
) -> dict[str, int]:
    files = 0
    imported = 0
    needs_review = 0
    for source_id, text in iter_email_texts(path):
        files += 1
        parsed = parse_schwab_trade_email(text, source_id=source_id, default_account=default_account)
        transactions = parsed.transactions or ([parsed.transaction] if parsed.transaction else [])
        status = "parsed" if transactions and parsed.confidence >= 0.75 else "needs_review"
        store.add_raw_import(
            source_type="gmail-schwab",
            source_id=source_id,
            raw_text=text,
            parsed=parsed.to_dict(),
            broker="schwab",
            account=default_account,
            status=status,
        )
        if not transactions:
            needs_review += 1
            continue
        for tx in transactions:
            if tx.confidence >= 0.75:
                store.upsert_transaction(tx)
                imported += 1
            else:
                needs_review += 1
    return {"files": files, "imported": imported, "needs_review": needs_review}


def _parse_econfirms_transactions(
    text: str,
    *,
    source_id: str,
    source_hash: str,
    default_account: str,
) -> tuple[list[TransactionInput], list[str]]:
    lines = [_clean_line(line) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if "Schwab eConfirms" not in text and "Schwab eConfirms™" not in text:
        return [], []

    transactions: list[TransactionInput] = []
    warnings: list[str] = []
    symbol_indexes = [idx for idx, line in enumerate(lines) if line.lower() == "symbol:"]
    for block_number, start in enumerate(symbol_indexes):
        end = symbol_indexes[block_number + 1] if block_number + 1 < len(symbol_indexes) else len(lines)
        block = lines[start:end]
        tx = _parse_econfirms_block(
            block,
            source_id=source_id,
            source_hash=source_hash,
            default_account=default_account,
            block_number=block_number,
        )
        if tx:
            transactions.append(tx)
        else:
            warnings.append(f"could not parse eConfirms block {block_number + 1}")
    return transactions, warnings


def _parse_econfirms_block(
    block: list[str],
    *,
    source_id: str,
    source_hash: str,
    default_account: str,
    block_number: int,
) -> TransactionInput | None:
    ticker = _line_after(block, "Symbol:").upper()
    action = _map_schwab_action(_line_after(block, "Action:"))
    trade_date = _parse_date(_line_after(block, "Trade Date:")) if _line_after(block, "Trade Date:") else ""
    settle_date = _parse_date(_line_after(block, "Settle Date:")) if _line_after(block, "Settle Date:") else ""
    table = _parse_econfirms_table(block)
    missing = [name for name, value in {"ticker": ticker, "action": action, "trade_date": trade_date, "table": table}.items() if not value]
    if missing or not table:
        return None
    quantity = table["quantity"]
    price = table["price"]
    amount = table["amount"]
    fees = table["fees"]
    tx_hash = stable_hash(
        "gmail-schwab",
        source_id,
        source_hash,
        block_number,
        ticker,
        action,
        trade_date,
        quantity,
        price,
        fees,
        amount,
    )
    return TransactionInput(
        broker="schwab",
        account=default_account,
        trade_date=trade_date,
        settle_date=settle_date,
        ticker=ticker,
        action=action,
        quantity=quantity,
        price=price,
        fees=fees,
        amount=amount,
        currency="USD",
        source_type="gmail",
        source_id=source_id,
        source_hash=tx_hash,
        confidence=1.0,
        notes="Parsed from Schwab eConfirms email. Review against broker statement before treating as official.",
    )


def _parse_econfirms_table(block: list[str]) -> dict[str, float] | None:
    totals_index = _find_line(block, "Totals")
    if totals_index >= 0:
        values = _numeric_values(block[totals_index + 1 :])
        if len(values) >= 4:
            quantity = values[0]
            principal = values[1]
            fees = values[2]
            amount = values[3]
            return {
                "quantity": quantity,
                "price": principal / quantity if quantity else 0.0,
                "fees": fees,
                "amount": amount,
            }

    total_amount_index = _find_line(block, "Total Amount")
    if total_amount_index < 0:
        return None
    values = _numeric_values(block[total_amount_index + 1 :])
    if len(values) >= 5:
        quantity = values[0]
        price = values[1]
        principal = values[2]
        total_amount = values[-1]
        return {"quantity": quantity, "price": price, "fees": abs(principal - total_amount), "amount": principal}
    if len(values) >= 4:
        quantity = values[0]
        price = values[1]
        principal = values[2]
        total_amount = values[3]
        return {"quantity": quantity, "price": price, "fees": abs(principal - total_amount), "amount": principal}
    return None


def _numeric_values(lines: list[str]) -> list[float]:
    values: list[float] = []
    for line in lines:
        if line.startswith("For the above") or line.startswith("Additional information") or line.startswith("800-"):
            break
        if line.lower() in {"quantity", "price", "principal", "charge and/or interest", "total amount"}:
            continue
        value = _money_or_number(line)
        if value is not None:
            values.append(value)
    return values


def _money_or_number(line: str) -> float | None:
    text = line.replace(",", "").replace("$", "").strip()
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text):
        return float(text)
    return None


def _map_schwab_action(value: str) -> str:
    lowered = value.lower()
    if lowered.startswith("purchase"):
        return "BUY"
    if lowered.startswith("sale") or lowered.startswith("sell"):
        return "SELL"
    return ""


def _line_after(lines: list[str], label: str) -> str:
    idx = _find_line(lines, label)
    if idx < 0 or idx + 1 >= len(lines):
        return ""
    return lines[idx + 1]


def _find_line(lines: list[str], label: str) -> int:
    lowered = label.lower()
    for idx, line in enumerate(lines):
        if line.lower() == lowered:
            return idx
    return -1


def _clean_line(line: str) -> str:
    stripped = line.strip()
    link_match = re.fullmatch(r"\[([^\]]+)\]\([^)]+\)", stripped)
    if link_match:
        return link_match.group(1).strip()
    return stripped


def _email_body(text: str) -> str:
    if "\nFrom:" not in text and not text.startswith("From:"):
        return text
    try:
        msg = Parser(policy=policy.default).parsestr(text)
    except Exception:
        return text
    if msg.is_multipart():
        parts = []
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                try:
                    parts.append(part.get_content())
                except Exception:
                    pass
        return "\n".join(parts) or text
    try:
        return msg.get_content()
    except Exception:
        return text


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _extract_action(text: str) -> str:
    lowered = text.lower()
    if re.search(r"\b(sold|sell|sale)\b", lowered):
        return "SELL"
    if re.search(r"\b(bought|buy|purchase|purchased)\b", lowered):
        return "BUY"
    return ""


def _extract_ticker(text: str) -> str:
    patterns = [
        rf"(?:symbol|ticker)\s*[:#]?\s*{TICKER_RE}",
        rf"(?:bought|sold|buy|sell|purchased)\s+[0-9,.]+\s+(?:shares?\s+)?(?:of\s+)?{TICKER_RE}\b",
        rf"\b{TICKER_RE}\s+(?:filled|executed|trade confirmation)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(match.lastindex or 1).upper()
    return ""


def _extract_quantity(text: str) -> float | None:
    patterns = [
        r"(?:quantity|qty)\s*[:#]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"([0-9][0-9,]*(?:\.[0-9]+)?)\s+shares?\b",
    ]
    return _first_float(patterns, text)


def _extract_price(text: str) -> float | None:
    patterns = [
        rf"(?:price|execution price|filled price)\s*[:#]?\s*{MONEY_RE}",
        rf"\bat\s+{MONEY_RE}\b",
    ]
    return _first_float(patterns, text)


def _extract_amount(text: str) -> float | None:
    patterns = [
        rf"(?:net amount|principal amount|amount)\s*[:#]?\s*{MONEY_RE}",
    ]
    return _first_float(patterns, text)


def _extract_fees(text: str) -> float | None:
    patterns = [
        rf"(?:commission|fee|fees)\s*[:#]?\s*{MONEY_RE}",
    ]
    return _first_float(patterns, text)


def _extract_trade_date(text: str) -> str:
    patterns = [
        r"(?:trade date|execution date|date)\s*[:#]?\s*([0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4})",
        r"(?:trade date|execution date|date)\s*[:#]?\s*([0-9]{4}-[0-9]{2}-[0-9]{2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return _parse_date(match.group(1))
    return ""


def _extract_header_date(text: str) -> str:
    match = re.search(r"^Date:\s*(.+)$", text, flags=re.MULTILINE | re.IGNORECASE)
    if not match:
        return ""
    try:
        from email.utils import parsedate_to_datetime

        return parsedate_to_datetime(match.group(1)).date().isoformat()
    except Exception:
        return ""


def _first_float(patterns: list[str], text: str) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1).replace(",", ""))
    return None


def _parse_date(value: str) -> str:
    value = value.strip()
    if re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", value):
        return value
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return value
