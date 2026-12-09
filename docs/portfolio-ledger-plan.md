# Portfolio Ledger Plan

## Goal

Build a local-first personal portfolio ledger that tracks holdings, transactions, cash flows, and review-ready portfolio snapshots without broker API dependency or automated trading.

This module exists to answer:

- What do I currently hold?
- What did I buy or sell, when, and why?
- What is my realized and unrealized return?
- Which positions need investment review in the knowledge base?
- What compact JSON can AI assistants read without exposing raw broker emails or secrets?

## Placement

Project home:

```text
/Users/xiaoye/Projects/investing/portfolio_ledger
```

Local data:

```text
/Users/xiaoye/Projects/investing/data/portfolio_ledger.db
```

The database is local-only and covered by the repo's `*.db` ignore rule.

## Non-Goals

- No automatic order placement.
- No broker API requirement for MVP.
- No tax-grade reporting.
- No direct Gmail OAuth in the Streamlit app.
- No storage of raw broker emails in Obsidian.

## Data Sources

1. Schwab trade confirmation emails exported from Gmail by Codex/Gmail connector or manual `.eml`/`.txt` export.
2. Manual CSV transactions for Guotai Haitong, Alipay funds, and correction entries.
3. Current holdings YAML or screenshots transcribed into YAML/CSV.
4. Market prices from existing AlphaPilot/yfinance code later at the UI layer.

## Commands

Initialize the DB:

```bash
cd /Users/xiaoye/Projects/investing
python -m portfolio_ledger init
```

Import Schwab email files:

```bash
python -m portfolio_ledger import-schwab-email ./data/gmail_exports/schwab --account Schwab-9958
```

Import manual transaction CSV:

```bash
python -m portfolio_ledger import-csv ./data/manual_transactions.csv --account Guotai-Haitong
```

Import current holdings snapshot:

```bash
python -m portfolio_ledger import-holdings-yaml /Users/xiaoye/Documents/personal-knowledge-base/configs/current-holdings.yaml --broker broker-screenshot --account Schwab-9958
```

Export compact AI/UI JSON:

```bash
python -m portfolio_ledger export-json --output ./data/portfolio_snapshot.json
```

## CSV Contract

Manual transaction CSV columns:

```csv
date,broker,account,ticker,action,quantity,price,fees,amount,currency,notes
2026-05-13,schwab,Schwab-9958,NVDA,BUY,22,224.21,0,4932.62,USD,initial import
```

Supported actions:

```text
BUY, SELL, DIVIDEND, INTEREST, FEE, DEPOSIT, WITHDRAWAL, TAX, TRANSFER
```

## Current Schema

`raw_imports`

- Stores raw email/manual import text and parsed JSON.
- Used for review and parser debugging.

`transactions`

- Stores normalized trades and cash-flow events.
- Uses `source_hash` to avoid duplicate imports.

`asset_snapshots`

- Stores observed holdings at a point in time.
- Useful when cost basis is missing but current exposure is known.

## Accounting Rule

The MVP uses average-cost accounting for personal review:

- Buys increase quantity and cost basis.
- Sells reduce quantity at average cost and create realized P&L.
- Dividends and interest are tracked separately.

Broker statements remain the official source for tax lots and tax reporting.

## UI Handoff Contract

Antigravity should build UI from these module calls first:

```python
from portfolio_ledger.store import LedgerStore
from portfolio_ledger.exports import build_ai_portfolio_snapshot

store = LedgerStore()
payload = build_ai_portfolio_snapshot(store)
```

The UI should not read raw emails by default. It should read:

- `summary`
- `positions_from_transactions`
- `latest_asset_snapshot`
- transaction count and raw import count

## Suggested UI Pages

1. Asset Overview
   - Total market value, cost, realized P&L, unrealized P&L, dividends.
   - Data freshness and pending review count.

2. Current Holdings
   - Ticker, account, quantity, average cost, market value, unrealized P&L, weight.
   - Highlight positions that exist in snapshots but have no transaction-derived cost basis.

3. Transaction Ledger
   - Filter by broker/account/ticker/action/date.
   - Show parsed confidence and source.

4. Review Queue
   - Raw imports with `needs_review`.
   - Allow manual correction before converting to transactions.

5. Knowledge-Base Export
   - Generate compact JSON or Markdown snapshot for Obsidian.
   - Never export raw emails or account numbers.

## Next Implementation Steps

1. Add Gmail connector workflow that saves Schwab confirmation emails as local `.eml`/`.txt` files under `data/gmail_exports/schwab`.
2. Add parser fixtures from real redacted Schwab emails.
3. Add transaction correction workflow for low-confidence parses.
4. Add yfinance price enrichment to the UI layer.
5. Add Obsidian export that writes only compact snapshots and review summaries.
