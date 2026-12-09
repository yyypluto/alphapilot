"""
Portfolio manager: unified data model for multi-account, multi-market holdings.
Persists to local SQLite (sensitive financial data stays on disk, not cloud).
"""

import csv
import io
import json
import uuid
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
from sqlalchemy import (
    create_engine,
    Column,
    Float,
    String,
    DateTime,
    Integer,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, sessionmaker

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DATABASE_URL = f"sqlite:///{DATA_DIR}/portfolio.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Holding(Base):
    __tablename__ = "holdings"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    account = Column(String, nullable=False, index=True)
    market = Column(String, nullable=False)       # "US" | "CN"
    ticker = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False, default="")
    quantity = Column(Float, nullable=False, default=0)
    avg_cost = Column(Float, nullable=False, default=0)
    currency = Column(String, nullable=False, default="USD")  # "USD" | "CNY"
    asset_type = Column(String, nullable=False, default="stock")  # stock/etf/fund/option
    last_price = Column(Float, default=0)
    last_updated = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("account", "ticker", name="uq_account_ticker"),
    )


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    account = Column(String, nullable=False, index=True)
    ticker = Column(String, nullable=False, index=True)
    action = Column(String, nullable=False)  # "buy" | "sell"
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    currency = Column(String, nullable=False, default="USD")
    tx_date = Column(String, nullable=False)
    notes = Column(String, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class ExchangeRate(Base):
    __tablename__ = "exchange_rates"

    id = Column(Integer, primary_key=True, autoincrement=True)
    pair = Column(String, nullable=False, unique=True)  # "USDCNY"
    rate = Column(Float, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)


init_db()


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------

def _session():
    return SessionLocal()


def upsert_holding(
    account: str,
    ticker: str,
    quantity: float,
    avg_cost: float,
    *,
    name: str = "",
    market: str = "US",
    currency: str = "USD",
    asset_type: str = "stock",
    last_price: float = 0,
) -> Holding:
    session = _session()
    try:
        existing = (
            session.query(Holding)
            .filter_by(account=account, ticker=ticker)
            .first()
        )
        if existing:
            existing.quantity = quantity
            existing.avg_cost = avg_cost
            existing.name = name or existing.name
            existing.market = market
            existing.currency = currency
            existing.asset_type = asset_type
            if last_price:
                existing.last_price = last_price
            existing.last_updated = datetime.utcnow()
            session.commit()
            session.refresh(existing)
            return existing
        else:
            h = Holding(
                account=account,
                ticker=ticker,
                quantity=quantity,
                avg_cost=avg_cost,
                name=name,
                market=market,
                currency=currency,
                asset_type=asset_type,
                last_price=last_price,
            )
            session.add(h)
            session.commit()
            session.refresh(h)
            return h
    finally:
        session.close()


def delete_holding(account: str, ticker: str) -> bool:
    session = _session()
    try:
        n = session.query(Holding).filter_by(account=account, ticker=ticker).delete()
        session.commit()
        return n > 0
    finally:
        session.close()


def get_all_holdings() -> List[dict]:
    session = _session()
    try:
        rows = session.query(Holding).order_by(Holding.account, Holding.ticker).all()
        return [
            {
                "id": r.id,
                "account": r.account,
                "market": r.market,
                "ticker": r.ticker,
                "name": r.name,
                "quantity": r.quantity,
                "avg_cost": r.avg_cost,
                "currency": r.currency,
                "asset_type": r.asset_type,
                "last_price": r.last_price,
                "last_updated": r.last_updated.isoformat() if r.last_updated else "",
            }
            for r in rows
        ]
    finally:
        session.close()


def get_holdings_df() -> pd.DataFrame:
    data = get_all_holdings()
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)


def get_portfolio_tickers() -> List[str]:
    """Return deduplicated list of tickers across all accounts."""
    session = _session()
    try:
        rows = session.query(Holding.ticker).distinct().all()
        return [r[0] for r in rows]
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Exchange rate
# ---------------------------------------------------------------------------

def set_exchange_rate(pair: str, rate: float):
    session = _session()
    try:
        existing = session.query(ExchangeRate).filter_by(pair=pair).first()
        if existing:
            existing.rate = rate
            existing.updated_at = datetime.utcnow()
        else:
            session.add(ExchangeRate(pair=pair, rate=rate))
        session.commit()
    finally:
        session.close()


def get_exchange_rate(pair: str = "USDCNY") -> float:
    session = _session()
    try:
        row = session.query(ExchangeRate).filter_by(pair=pair).first()
        return row.rate if row else 7.25  # sensible default
    finally:
        session.close()


# ---------------------------------------------------------------------------
# CSV import for A-share manual entry
# ---------------------------------------------------------------------------

def import_csv(file_content: Union[str, bytes], account: str = "A股账户") -> int:
    """
    Import holdings from CSV.
    Expected columns: ticker, name, quantity, avg_cost
    Optional columns: asset_type, currency, market
    Returns number of rows imported.
    """
    if isinstance(file_content, bytes):
        file_content = file_content.decode("utf-8-sig")

    reader = csv.DictReader(io.StringIO(file_content))
    count = 0
    for row in reader:
        ticker = row.get("ticker", "").strip()
        if not ticker:
            continue
        upsert_holding(
            account=account,
            ticker=ticker,
            quantity=float(row.get("quantity", 0)),
            avg_cost=float(row.get("avg_cost", 0)),
            name=row.get("name", ""),
            market=row.get("market", "CN"),
            currency=row.get("currency", "CNY"),
            asset_type=row.get("asset_type", "stock"),
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Portfolio analytics
# ---------------------------------------------------------------------------

def compute_portfolio_summary(holdings_df: pd.DataFrame, usd_cny: float = 7.25) -> dict:
    """
    Compute consolidated portfolio metrics.
    All values converted to USD for the summary.
    """
    if holdings_df.empty:
        return {
            "total_cost_usd": 0,
            "total_value_usd": 0,
            "total_pnl_usd": 0,
            "total_pnl_pct": 0,
            "us_value_usd": 0,
            "cn_value_usd": 0,
            "by_account": {},
        }

    df = holdings_df.copy()
    df["cost_local"] = df["quantity"] * df["avg_cost"]
    df["value_local"] = df["quantity"] * df["last_price"]
    df["pnl_local"] = df["value_local"] - df["cost_local"]

    df["fx"] = df["currency"].apply(lambda c: 1.0 if c == "USD" else 1.0 / usd_cny)
    df["cost_usd"] = df["cost_local"] * df["fx"]
    df["value_usd"] = df["value_local"] * df["fx"]
    df["pnl_usd"] = df["value_usd"] - df["cost_usd"]

    total_cost = df["cost_usd"].sum()
    total_value = df["value_usd"].sum()
    total_pnl = total_value - total_cost

    by_account = {}
    for acct, grp in df.groupby("account"):
        by_account[acct] = {
            "cost_usd": grp["cost_usd"].sum(),
            "value_usd": grp["value_usd"].sum(),
            "pnl_usd": grp["value_usd"].sum() - grp["cost_usd"].sum(),
        }

    return {
        "total_cost_usd": total_cost,
        "total_value_usd": total_value,
        "total_pnl_usd": total_pnl,
        "total_pnl_pct": (total_pnl / total_cost * 100) if total_cost else 0,
        "us_value_usd": df.loc[df["currency"] == "USD", "value_usd"].sum(),
        "cn_value_usd": df.loc[df["currency"] == "CNY", "value_usd"].sum(),
        "by_account": by_account,
    }


def update_prices_from_yfinance(holdings_df: pd.DataFrame) -> pd.DataFrame:
    """Fetch latest prices via yfinance and update local DB."""
    if holdings_df.empty:
        return holdings_df

    import yfinance as yf

    us_tickers = holdings_df.loc[holdings_df["market"] == "US", "ticker"].unique().tolist()
    cn_tickers = holdings_df.loc[holdings_df["market"] == "CN", "ticker"].unique().tolist()

    price_map: Dict[str, float] = {}

    if us_tickers:
        try:
            data = yf.download(us_tickers, period="1d", progress=False)
            if not data.empty:
                close = data["Close"]
                if isinstance(close, pd.Series):
                    close = close.to_frame(name=us_tickers[0])
                for t in us_tickers:
                    if t in close.columns and not close[t].dropna().empty:
                        price_map[t] = float(close[t].dropna().iloc[-1])
        except Exception:
            pass

    if cn_tickers:
        try:
            import akshare as ak
            for t in cn_tickers:
                try:
                    code = t.split(".")[0] if "." in t else t
                    df_quote = ak.stock_zh_a_spot_em()
                    match = df_quote[df_quote["代码"] == code]
                    if not match.empty:
                        price_map[t] = float(match.iloc[0]["最新价"])
                except Exception:
                    pass
        except ImportError:
            pass

    session = _session()
    try:
        for t, price in price_map.items():
            rows = session.query(Holding).filter_by(ticker=t).all()
            for row in rows:
                row.last_price = price
                row.last_updated = datetime.utcnow()
        session.commit()
    finally:
        session.close()

    updated = get_holdings_df()
    return updated
