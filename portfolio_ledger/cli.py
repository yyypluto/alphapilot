from __future__ import annotations

import argparse
import json
from typing import Any

from .exports import build_ai_portfolio_snapshot, write_ai_portfolio_snapshot
from .gmail_importer import import_schwab_email_path
from .manual_importer import import_holdings_yaml_snapshot, import_transactions_csv
from .market_data import cached_price_map, market_status, refresh_market_prices
from .store import LedgerStore, default_db_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="portfolio-ledger")
    parser.add_argument("--db", default=str(default_db_path()), help="SQLite database path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Create the local ledger database")

    email_parser = sub.add_parser("import-schwab-email", help="Import Schwab trade confirmation emails from .txt/.eml files")
    email_parser.add_argument("path", help="Email file or directory")
    email_parser.add_argument("--account", default="Schwab", help="Local account label")

    csv_parser = sub.add_parser("import-csv", help="Import manual transaction CSV")
    csv_parser.add_argument("path")
    csv_parser.add_argument("--account", default="manual")

    holdings_parser = sub.add_parser("import-holdings-yaml", help="Import current holdings YAML as a position snapshot")
    holdings_parser.add_argument("path")
    holdings_parser.add_argument("--broker", default="manual")
    holdings_parser.add_argument("--account", default="current")

    positions_parser = sub.add_parser("positions", help="Show positions computed from transactions")
    positions_parser.add_argument("--format", choices=["json", "table"], default="table")
    positions_parser.add_argument("--with-market-cache", action="store_true", help="Apply latest cached prices")

    summary_parser = sub.add_parser("summary", help="Show ledger summary")
    summary_parser.add_argument("--format", choices=["json", "table"], default="table")
    summary_parser.add_argument("--with-market-cache", action="store_true", help="Apply latest cached prices")

    export_parser = sub.add_parser("export-json", help="Export compact JSON snapshot for AI or UI layers")
    export_parser.add_argument("--output", required=True)

    market_parser = sub.add_parser("market", help="Local market price cache commands")
    market_sub = market_parser.add_subparsers(dest="market_command", required=True)
    market_refresh = market_sub.add_parser("refresh", help="Fetch latest prices into the local cache")
    market_refresh.add_argument("--ticker", action="append", default=None, help="Ticker to refresh; repeat for multiple")
    market_refresh.add_argument("--provider", default="yfinance")
    market_status_parser = market_sub.add_parser("status", help="Show cached market data freshness")
    market_status_parser.add_argument("--format", choices=["json", "table"], default="table")

    serve_api_parser = sub.add_parser("serve-api", help="Run the local portfolio API")
    serve_api_parser.add_argument("--host", default="127.0.0.1")
    serve_api_parser.add_argument("--port", type=int, default=8015)
    serve_api_parser.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)
    store = LedgerStore(args.db)
    try:
        if args.command == "init":
            store.init()
            print(f"Initialized portfolio ledger: {store.db_path}")
            return 0
        if args.command == "import-schwab-email":
            result = import_schwab_email_path(store, args.path, default_account=args.account)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "import-csv":
            count = import_transactions_csv(store, args.path, default_account=args.account)
            print(f"Imported {count} transaction(s)")
            return 0
        if args.command == "import-holdings-yaml":
            count = import_holdings_yaml_snapshot(store, args.path, default_broker=args.broker, default_account=args.account)
            print(f"Imported {count} holding snapshot row(s)")
            return 0
        if args.command == "positions":
            price_map = cached_price_map(store) if args.with_market_cache else None
            return _print_payload(store.positions(price_map), args.format)
        if args.command == "summary":
            price_map = cached_price_map(store) if args.with_market_cache else None
            return _print_payload(store.summary(price_map), args.format)
        if args.command == "export-json":
            target = write_ai_portfolio_snapshot(store, args.output, cached_price_map(store))
            print(f"Wrote {target}")
            return 0
        if args.command == "market" and args.market_command == "refresh":
            result = refresh_market_prices(store, args.ticker, provider=args.provider)
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.command == "market" and args.market_command == "status":
            return _print_payload(market_status(store), args.format)
        if args.command == "serve-api":
            return _serve_api(args.db, args.host, args.port, args.reload)
    finally:
        store.close()
    return 2


def _print_payload(payload: Any, output_format: str) -> int:
    if output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if isinstance(payload, dict):
        for key, value in payload.items():
            print(f"{key}: {value}")
        return 0
    for row in payload:
        print(
            f"{row.get('account','')} {row.get('ticker',''):<8} "
            f"qty={row.get('quantity', 0):,.4g} avg={row.get('avg_cost', 0):,.4g} "
            f"cost={row.get('cost_basis', 0):,.2f} realized={row.get('realized_pnl', 0):,.2f}"
        )
    return 0


def _serve_api(db_path: str, host: str, port: int, reload: bool) -> int:
    import os

    import uvicorn

    os.environ["PORTFOLIO_LEDGER_DB"] = db_path
    uvicorn.run("portfolio_ledger.api:app", host=host, port=port, reload=reload)
    return 0
