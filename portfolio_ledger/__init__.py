"""Local-first portfolio ledger for personal holdings and trade review.

This package is intentionally read-only with respect to broker accounts. It
stores local observations from Gmail trade confirmations, manual CSV imports,
and snapshot inputs so UI agents can build dashboards without touching broker
APIs or order placement.
"""

from .store import LedgerStore, default_db_path

__all__ = ["LedgerStore", "default_db_path"]
