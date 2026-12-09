"""
Schwab API connector using schwab-py.

Setup:
1. Register at https://developer.schwab.com
2. Create an app with callback URL: https://127.0.0.1:8182
3. Wait for approval (status: "Ready for Use")
4. Run `schwab-generate-token.py` or use the setup flow below to create a token
5. Add SCHWAB_API_KEY and SCHWAB_APP_SECRET to .streamlit/secrets.toml

Token expires every 7 days; re-run the auth flow to refresh.
Requires Python 3.10+ and `pip install schwab-py`.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import streamlit as st

try:
    import schwab  # noqa: F401
    _HAS_SCHWAB = True
except ImportError:
    _HAS_SCHWAB = False

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
TOKEN_PATH = DATA_DIR / "schwab_token.json"


def _get_credentials() -> Tuple[str, str, str]:
    """Read Schwab credentials from Streamlit secrets or env vars."""
    try:
        api_key = st.secrets["SCHWAB_API_KEY"]
        app_secret = st.secrets["SCHWAB_APP_SECRET"]
    except (FileNotFoundError, KeyError):
        api_key = os.getenv("SCHWAB_API_KEY", "")
        app_secret = os.getenv("SCHWAB_APP_SECRET", "")

    try:
        callback_url = st.secrets.get("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182")
    except (FileNotFoundError, KeyError):
        callback_url = os.getenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182")

    return api_key, app_secret, callback_url


def is_configured() -> bool:
    if not _HAS_SCHWAB:
        return False
    api_key, app_secret, _ = _get_credentials()
    return bool(api_key and app_secret)


def has_valid_token() -> bool:
    return TOKEN_PATH.exists() and TOKEN_PATH.stat().st_size > 10


def get_client():
    """
    Create a Schwab client from an existing token file.
    Returns None if credentials are missing or token is invalid.
    """
    if not is_configured():
        return None
    if not has_valid_token():
        return None

    try:
        from schwab.auth import client_from_token_file
        api_key, app_secret, _ = _get_credentials()
        return client_from_token_file(str(TOKEN_PATH), api_key, app_secret)
    except Exception as e:
        st.warning(f"Schwab token may be expired (7-day limit). Re-run auth flow. Error: {e}")
        return None


def run_manual_auth() -> bool:
    """
    Run the manual OAuth flow (copy-paste URLs).
    Use this when the token is missing or expired.
    Returns True on success.
    """
    if not is_configured():
        return False

    try:
        from schwab.auth import client_from_manual_flow
        api_key, app_secret, callback_url = _get_credentials()
        client_from_manual_flow(
            api_key, app_secret, callback_url, str(TOKEN_PATH)
        )
        return True
    except Exception as e:
        st.error(f"Schwab auth failed: {e}")
        return False


def fetch_accounts(client) -> list:
    """Fetch all linked account info with positions."""
    import httpx
    resp = client.get_accounts(fields=client.Account.Fields.POSITIONS)
    if resp.status_code != httpx.codes.OK:
        return []
    return resp.json()


def fetch_account_numbers(client) -> list:
    """Fetch account number to hash mapping."""
    import httpx
    resp = client.get_account_numbers()
    if resp.status_code != httpx.codes.OK:
        return []
    return resp.json()


def sync_positions_to_db(client) -> int:
    """
    Pull all positions from Schwab and upsert into local portfolio DB.
    Returns number of positions synced.
    """
    from portfolio_manager import upsert_holding

    accounts = fetch_accounts(client)
    count = 0

    for acct_data in accounts:
        sec_account = acct_data.get("securitiesAccount", {})
        acct_num = sec_account.get("accountNumber", "Schwab")
        acct_label = f"Schwab-{acct_num[-4:]}" if len(acct_num) >= 4 else "Schwab"
        positions = sec_account.get("positions", [])

        for pos in positions:
            instrument = pos.get("instrument", {})
            ticker = instrument.get("symbol", "")
            if not ticker:
                continue

            asset_type_raw = instrument.get("assetType", "EQUITY")
            asset_type = "etf" if asset_type_raw == "COLLECTIVE_INVESTMENT" else "stock"

            quantity = pos.get("longQuantity", 0) - pos.get("shortQuantity", 0)
            avg_cost = pos.get("averagePrice", 0)
            market_value = pos.get("marketValue", 0)
            last_price = (market_value / quantity) if quantity else 0

            upsert_holding(
                account=acct_label,
                ticker=ticker,
                quantity=quantity,
                avg_cost=avg_cost,
                name=instrument.get("description", ticker),
                market="US",
                currency="USD",
                asset_type=asset_type,
                last_price=last_price,
            )
            count += 1

    return count
