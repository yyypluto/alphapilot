from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .exports import build_ai_portfolio_snapshot
from .market_data import (
    build_portfolio_report,
    cached_price_map,
    market_status,
    portfolio_tickers,
    refresh_market_prices,
)
from .store import LedgerStore, default_db_path
from .price_levels import PriceLevelsServiceError, calculate_portfolio_levels


class RefreshRequest(BaseModel):
    tickers: Optional[List[str]] = Field(default=None)
    provider: str = "yfinance"


class LevelsRefreshRequest(BaseModel):
    tickers: Optional[List[str]] = Field(default=None)
    lookback: int = Field(default=252, ge=120, le=1000)
    timeout: float = Field(default=30.0, gt=0, le=600)


def create_app(db_path: str | Path | None = None) -> FastAPI:
    resolved_db_path = Path(db_path or os.environ.get("PORTFOLIO_LEDGER_DB") or default_db_path()).expanduser()
    app = FastAPI(
        title="Portfolio Ledger API",
        version="0.1.0",
        description="Local-only portfolio ledger API. It returns compact derived data, never raw broker emails.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @contextmanager
    def store_scope() -> Iterator[LedgerStore]:
        store = LedgerStore(resolved_db_path)
        try:
            store.init()
            yield store
        finally:
            store.close()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "db_path": str(resolved_db_path), "privacy": "local-only"}

    @app.get("/api/portfolio/snapshot")
    def portfolio_snapshot() -> dict[str, Any]:
        with store_scope() as store:
            tickers = portfolio_tickers(store)
            price_map = cached_price_map(store, tickers)
            payload = build_ai_portfolio_snapshot(store, price_map)
            payload["market_status"] = market_status(store, tickers)
            return payload

    @app.get("/api/positions")
    def positions() -> dict[str, Any]:
        with store_scope() as store:
            tickers = portfolio_tickers(store)
            price_map = cached_price_map(store, tickers)
            return {
                "positions": store.positions(price_map),
                "market_status": market_status(store, tickers),
            }

    @app.get("/api/transactions")
    def transactions(
        ticker: Optional[str] = None,
        account: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> dict[str, Any]:
        with store_scope() as store:
            rows = store.transactions()
        if ticker:
            rows = [row for row in rows if str(row.get("ticker") or "").upper() == ticker.upper()]
        if account:
            rows = [row for row in rows if str(row.get("account") or "") == account]
        if action:
            rows = [row for row in rows if str(row.get("action") or "").upper() == action.upper()]
        rows = sorted(rows, key=lambda row: (row.get("trade_date", ""), row.get("_rowid", 0)), reverse=True)
        safe_rows = [_sanitize_transaction(row) for row in rows[:limit]]
        return {"transactions": safe_rows, "count": len(safe_rows)}

    @app.get("/api/market/status")
    def market_status_endpoint() -> dict[str, Any]:
        with store_scope() as store:
            return market_status(store)

    @app.post("/api/market/refresh")
    def refresh_market_endpoint(request: RefreshRequest) -> dict[str, Any]:
        with store_scope() as store:
            return refresh_market_prices(store, request.tickers, provider=request.provider)

    @app.get("/api/market/levels")
    def market_levels_endpoint(
        ticker: Optional[List[str]] = Query(default=None),
        cache_policy: str = Query(default="only", pattern="^(only|prefer|refresh)$"),
        lookback: int = Query(default=252, ge=120, le=1000),
        timeout: float = Query(default=30.0, gt=0, le=600),
    ) -> dict[str, Any]:
        with store_scope() as store:
            tickers = ticker or portfolio_tickers(store)
        return _calculate_levels_or_http_error(tickers, cache_policy, lookback, timeout)

    @app.post("/api/market/levels/refresh")
    def refresh_market_levels_endpoint(request: LevelsRefreshRequest) -> dict[str, Any]:
        with store_scope() as store:
            tickers = request.tickers or portfolio_tickers(store)
        return _calculate_levels_or_http_error(tickers, "refresh", request.lookback, request.timeout)

    @app.get("/api/reports/summary")
    def report_summary() -> dict[str, Any]:
        with store_scope() as store:
            return build_portfolio_report(store)

    @app.get("/api/export/kb")
    def export_kb() -> dict[str, Any]:
        with store_scope() as store:
            tickers = portfolio_tickers(store)
            price_map = cached_price_map(store, tickers)
            return {
                "portfolio_snapshot": build_ai_portfolio_snapshot(store, price_map),
                "portfolio_report": build_portfolio_report(store),
                "privacy_boundary": "Sanitized local portfolio context. Raw emails and full account numbers are excluded.",
            }

    return app


def _calculate_levels_or_http_error(
    tickers: List[str], cache_policy: str, lookback: int, timeout: float
) -> dict[str, Any]:
    try:
        return calculate_portfolio_levels(
            tickers,
            cache_policy=cache_policy,
            lookback=lookback,
            timeout=timeout,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PriceLevelsServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _sanitize_transaction(row: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "_rowid",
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
        "confidence",
        "notes",
        "created_at",
    }
    return {key: row.get(key) for key in allowed if key in row}


app = create_app()
