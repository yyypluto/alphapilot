# Portfolio Ledger UI Skill

Use this skill when implementing the personal portfolio ledger UI for `/Users/xiaoye/Projects/investing`.

## Mission

Build a local read-only portfolio visualization and review interface on top of `portfolio_ledger`. Do not build broker trading, automated order placement, or tax reporting.

## Hard Boundaries

- Do not send raw broker emails, account numbers, token files, or SQLite databases to external services.
- Do not place trades or add buttons that look like order-entry flows.
- Do not require Schwab API access for the MVP.
- Do not store raw emails in Obsidian.
- Treat broker statements as official records; this UI is a personal review layer.

## Data Layer

Use the existing module:

```python
from portfolio_ledger.store import LedgerStore
from portfolio_ledger.exports import build_ai_portfolio_snapshot

store = LedgerStore()
payload = build_ai_portfolio_snapshot(store)
```

Important payload fields:

- `summary`
- `positions_from_transactions`
- `latest_asset_snapshot`
- `transaction_count`
- `raw_import_count`

## Required Pages

1. Asset Overview
   - Total cost, market value, realized P&L, unrealized P&L, dividends.
   - Show data freshness and whether transaction-derived positions are complete.

2. Current Holdings
   - Ticker, account, quantity, cost basis, average cost, current value, P&L, weight.
   - Clearly distinguish transaction-derived positions from snapshot-only positions.

3. Transaction Ledger
   - Table with broker, account, date, ticker, action, quantity, price, fees, amount, source, confidence.
   - Filters by ticker, account, action, and date.

4. Review Queue
   - Show raw imports whose parser confidence is low or status is `needs_review`.
   - Provide a manual correction path, but keep it local.

5. KB Export
   - Export compact portfolio JSON or Markdown for the personal knowledge base.
   - The export must exclude raw broker email text and full account numbers.

## UX Requirements

- This is an operational investing tool, not a marketing page.
- Use dense, readable tables and restrained charts.
- Surface missing cost basis, stale prices, low-confidence imports, and snapshot-only holdings.
- Make the first screen the actual dashboard, not a landing page.
- Keep copy factual and concise.

## Acceptance Checks

Before finishing:

```bash
cd /Users/xiaoye/Projects/investing
python -m portfolio_ledger summary --format json
python -m portfolio_ledger positions --format json
python -m portfolio_ledger export-json --output /tmp/portfolio-ledger-ui-smoke.json
```

Then run the app locally and verify:

- The UI renders with an empty DB.
- The UI renders with snapshot-only holdings.
- The UI renders with transaction-derived positions.
- No raw email body or secrets appear on screen by default.
