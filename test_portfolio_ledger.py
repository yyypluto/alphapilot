from pathlib import Path

from portfolio_ledger.calculator import compute_positions
from portfolio_ledger.gmail_importer import parse_schwab_trade_email
from portfolio_ledger.manual_importer import import_holdings_yaml_snapshot
from portfolio_ledger.models import TransactionInput
from portfolio_ledger.store import LedgerStore


def test_parse_schwab_trade_email_basic_buy():
    text = """
    From: Schwab <alerts@example.com>
    Date: Wed, 13 May 2026 10:00:00 -0400

    Trade confirmation
    You bought 22 shares of NVDA at $224.21.
    Symbol: NVDA
    Quantity: 22
    Price: $224.21
    Trade Date: 05/13/2026
    Net Amount: $4,932.62
    """
    parsed = parse_schwab_trade_email(text, source_id="sample")
    assert parsed.transaction is not None
    assert parsed.transaction.action == "BUY"
    assert parsed.transaction.ticker == "NVDA"
    assert parsed.transaction.quantity == 22
    assert parsed.transaction.price == 224.21
    assert parsed.confidence == 1.0
    assert len(parsed.transactions) == 1


def test_parse_schwab_econfirms_multiple_trades():
    text = """
    Account ending: 958
    Schwab eConfirms™

    Symbol:
    [TQQQ](https://example.com)
    Security Description:
    ProShares UltraPro QQQ
    Action:
    Purchase
    Trade Date:
    05/13/26
    Settle Date:
    05/14/26
    Quantity
    Price
    Principal
    Charge and/or Interest
    Total Amount
    10
    $76.62
    $766.20
    $766.20
    Additional information for this security:

    Symbol:
    [MU](https://example.com)
    Security Description:
    MICRON TECHNOLOGY IN
    Action:
    Sale
    Trade Date:
    05/13/26
    Settle Date:
    05/14/26
    Quantity
    Price
    Principal
    Charge and/or Interest
    Total Amount
    1
    $803.63
    $803.63
    $0.02
    $803.61
    Additional information for this security:
    """
    parsed = parse_schwab_trade_email(text, source_id="econfirms")
    assert len(parsed.transactions) == 2
    assert parsed.transactions[0].ticker == "TQQQ"
    assert parsed.transactions[0].action == "BUY"
    assert parsed.transactions[0].quantity == 10
    assert parsed.transactions[1].ticker == "MU"
    assert parsed.transactions[1].action == "SELL"
    assert round(parsed.transactions[1].fees, 2) == 0.02
    assert parsed.transactions[1].amount == 803.63


def test_parse_schwab_econfirms_short_option_with_industry_fee():
    text = """
    Account ending: 958
    Schwab eConfirms™

    Symbol:
    [QLD 04/17/2026 59.50 P](https://example.com)
    Security Description:
    PROSHR QQQ 2X 04/17/2026 $59.5 Put
    Action:
    Sale
    Trade Date:
    03/12/26
    Settle Date:
    03/13/26
    Quantity
    Price
    Principal
    Charge and/or Interest
    Total Amount
    1
    $2.00
    $200.00
    $0.65
    Industry Fee:
    $0.01
    Total:
    $0.66
    $199.34
    Additional information for this security:
    """
    parsed = parse_schwab_trade_email(text, source_id="short-option")
    assert len(parsed.transactions) == 1
    option = parsed.transactions[0]
    assert option.ticker == "QLD 04/17/2026 59.50 P"
    assert option.action == "SELL"
    assert option.quantity == 1
    assert option.price == 2.00
    assert round(option.fees, 2) == 0.66
    assert option.amount == 200.00


def test_compute_positions_average_cost_realized_pnl():
    txs = [
        TransactionInput("schwab", "main", "2026-01-01", "NVDA", "BUY", 10, 100).normalized(),
        TransactionInput("schwab", "main", "2026-01-02", "NVDA", "BUY", 10, 120).normalized(),
        TransactionInput("schwab", "main", "2026-01-03", "NVDA", "SELL", 5, 130).normalized(),
    ]
    positions = compute_positions(txs)
    nvda = positions[0]
    assert nvda["quantity"] == 15
    assert round(nvda["avg_cost"], 2) == 110.00
    assert round(nvda["realized_pnl"], 2) == 100.00


def test_compute_positions_uses_rowid_for_same_day_order():
    txs = [
        {
            **TransactionInput("schwab", "main", "2026-01-01", "QLD", "BUY", 5, 88.58).normalized(),
            "_rowid": 1,
            "created_at": "2026-01-01T00:00:00",
        },
        {
            **TransactionInput("schwab", "main", "2026-01-01", "QLD", "SELL", 3, 90.70, fees=0.01).normalized(),
            "_rowid": 2,
            "created_at": "2026-01-01T00:00:00",
        },
    ]
    qld = compute_positions(txs)[0]
    assert qld["quantity"] == 2
    assert round(qld["cost_basis"], 2) == 177.16
    assert round(qld["realized_pnl"], 2) == 6.35


def test_compute_positions_auto_expires_short_option():
    txs = [
        TransactionInput(
            "schwab",
            "main",
            "2000-01-01",
            "QLD 01/21/2000 59.50 P",
            "SELL",
            1,
            2.00,
            fees=0.66,
        ).normalized()
    ]
    option = compute_positions(txs, as_of="2000-01-22")[0]
    assert option["quantity"] == 0
    assert option["open"] is False
    assert option["expired"] is True
    assert option["expiration_date"] == "2000-01-21"
    assert round(option["realized_pnl"], 2) == 199.34


def test_import_holdings_yaml_snapshot(tmp_path: Path):
    yaml_path = tmp_path / "holdings.yaml"
    yaml_path.write_text(
        """
        # Created: 2026-05-13
        holdings:
          - ticker: NVDA
            quantity: 22
            asset_type: stock
          - ticker: QLD
            quantity: 5
            asset_type: etf
        """,
        encoding="utf-8",
    )
    store = LedgerStore(tmp_path / "ledger.db")
    try:
        count = import_holdings_yaml_snapshot(store, yaml_path, default_broker="screenshot", default_account="broker")
        assert count == 2
        rows = store.latest_asset_snapshot()
        assert {row["ticker"] for row in rows} == {"NVDA", "QLD"}
    finally:
        store.close()
