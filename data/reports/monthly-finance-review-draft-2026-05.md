# Monthly Personal Finance Review Draft

Generated: 2026-05-20 00:32 +08

## Scope

Local-only review draft built from:

- Portfolio ledger summary from `data/portfolio_ledger.db`
- Latest exported snapshot in `data/portfolio_exports/portfolio-ledger-2026-05-15.json`
- Current holdings note in `/Users/xiaoye/Documents/personal-knowledge-base/configs/current-holdings.yaml`
- KB planning / progress notes in `/Users/xiaoye/Documents/personal-knowledge-base/docs/portfolio-initial-analysis-plan.md`
- KB governance notes in `/Users/xiaoye/Documents/personal-knowledge-base/docs/sota-kb-investment-assistant-checklist.md`
- KB context notes in `/Users/xiaoye/Documents/personal-knowledge-base/.omx/context/goal-three-project-sota-kb-20260513.md`
- KB plan notes in `/Users/xiaoye/Documents/personal-knowledge-base/.omx/plans/goal-three-project-sota-kb-20260513.md`

Privacy boundary:

- No raw email bodies, full account numbers, tokens, or SQLite dumps are included.
- Market values are omitted where current prices are not cached locally.

## Portfolio Summary

- Open positions: 12
- Total cost basis: 61,432.02 USD
- Total market value: not priced locally in this run
- Realized PnL: 9,531.27 USD
- Unrealized PnL: not computed in this run because current prices were unavailable
- Dividends: 0.00 USD
- Total PnL: 9,531.27 USD

### Current Open Positions

Exposure is shown by cost basis because the local market price cache did not have current marks for this run.

| Ticker | Account | Quantity | Cost Basis | Est. Weight |
| --- | --- | ---: | ---: | ---: |
| BOXX | Schwab-9958 | 187 | 21,793.09 | 35.48% |
| GOOG | Schwab-9958 | 60 | 18,484.13 | 30.09% |
| MU | Schwab-9958 | 14 | 7,988.14 | 13.00% |
| NVDA | Schwab-9958 | 22 | 4,106.87 | 6.69% |
| AEP | Schwab-9958 | 25 | 3,280.40 | 5.34% |
| MRVL | Schwab-9958 | 14 | 2,399.60 | 3.91% |
| TQQQ | Schwab-9958 | 10 | 766.20 | 1.25% |
| GFS | Schwab-9958 | 10 | 722.50 | 1.18% |
| DRAM | Schwab-9958 | 15 | 714.10 | 1.16% |
| FORM | Schwab-9958 | 5 | 672.36 | 1.09% |
| QLD | Schwab-9958 | 5 | 423.64 | 0.69% |
| NEOV | Schwab-9958 | 20 | 81.00 | 0.13% |

## PnL Readout

### Realized PnL

The book has produced realized gains in a few concentrated names and a broader set of completed trades:

- MU: 6,593.61 USD
- GOOG: 862.88 USD
- NVDA: 694.60 USD
- AAOI: 444.22 USD
- WDC: 351.44 USD
- GFS: 108.23 USD
- AVGO: 72.10 USD
- MSFT: 69.21 USD
- ASX: 49.19 USD
- NOK: 42.48 USD

### Unrealized PnL

- Unrealized PnL could not be calculated in this draft because current market marks were not available in the local cache used for the run.
- If you want a priced follow-up, refresh the local market cache and regenerate the review.

## Risk Exposures

### Concentration

- BOXX and GOOG together represent about 65.6% of cost basis exposure.
- MU adds another 13.0%.
- The top 3 positions therefore dominate most of the book’s capital at work.

### Theme / Factor Exposure

- Large exposure to megacap AI and semis through GOOG, MU, NVDA, and MRVL.
- Defensive cash-like exposure through BOXX.
- Leveraged beta exposure through TQQQ and QLD, even though their cost basis weight is relatively small.
- AEP provides a more defensive utility sleeve, but it is not large enough to offset the overall tech and beta tilt.

### Portfolio Shape

- The portfolio appears to mix tactical trading, income-like cash management, and concentrated tech positions.
- Realized PnL is meaningful relative to the open-book cost basis, suggesting active rotation rather than passive holding.
- Current open positions show no priced unrealized gains/losses in this run because market marks were unavailable locally.

## What Changed Since The Last Review

Based on the local notes and exports reviewed here:

- The canonical current holdings note is now tied to the `portfolio_ledger.db` open-position set.
- The KB plan emphasizes raw-first archive, source notes, and `## Change Log` discipline for stock writeups.
- The knowledge base docs now explicitly treat `portfolio_ledger.db` as the portfolio fact source rather than the legacy portfolio database.

## Open Questions

1. Which of the current tech holdings are intended as long-term core positions versus shorter-horizon trades?
2. Should BOXX remain the main cash substitute, or is it acting as parking capital for upcoming redeployment?
3. Do TQQQ and QLD represent a deliberate tactical overlay or a legacy allocation that should be reduced?
4. Which realized gains should be banked versus recycled into the semis/AI sleeve?
5. Should the next monthly review include a priced mark-to-market pass so unrealized PnL can be shown alongside realized PnL?

## Source Notes

- `data/portfolio_ledger.db`
- `data/portfolio_exports/portfolio-ledger-2026-05-15.json`
- `/Users/xiaoye/Documents/personal-knowledge-base/configs/current-holdings.yaml`
- `/Users/xiaoye/Documents/personal-knowledge-base/docs/portfolio-initial-analysis-plan.md`
- `/Users/xiaoye/Documents/personal-knowledge-base/docs/sota-kb-investment-assistant-checklist.md`
- `/Users/xiaoye/Documents/personal-knowledge-base/.omx/context/goal-three-project-sota-kb-20260513.md`
- `/Users/xiaoye/Documents/personal-knowledge-base/.omx/plans/goal-three-project-sota-kb-20260513.md`

## Change Log

- 2026-05-20: Initial monthly finance review draft generated from local ledger summary and local KB planning notes.
- 2026-05-20: Draft intentionally excludes raw account identifiers, email bodies, tokens, and database dumps.
- 2026-05-20: Unrealized PnL omitted because the local price cache had no usable marks during this run.
