"""
Unified entrypoint for running backtests across different backends.
"""

from __future__ import annotations

from typing import Dict, Protocol

from backtesting.backends.legacy import LegacyBacktestBackend
from backtesting.backends.lean import LeanBacktestBackend
from backtesting.models import BacktestRequest, BacktestResult


class BacktestBackend(Protocol):
    name: str

    def is_available(self) -> bool:
        ...

    def run(self, request: BacktestRequest) -> BacktestResult:
        ...


_BACKENDS: Dict[str, BacktestBackend] = {
    "legacy": LegacyBacktestBackend(),
    "lean": LeanBacktestBackend(),
}


def get_backend(name: str) -> BacktestBackend:
    try:
        return _BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown backtest backend: {name}") from exc


def list_backends() -> Dict[str, bool]:
    return {name: backend.is_available() for name, backend in _BACKENDS.items()}


def run_backtest(request: BacktestRequest) -> BacktestResult:
    backend = get_backend(request.backend)
    return backend.run(request)
