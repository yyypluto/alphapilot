from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "price-levels.v1"
DEFAULT_ANALYSIS_ROOT = Path("/Users/xiaoye/Projects/data_analysis_stock/daily_stock_analysis")
TICKER_RE = re.compile(r"^[A-Za-z0-9.^_-]{1,24}$")
VALID_CACHE_POLICIES = {"only", "prefer", "refresh"}


class PriceLevelsServiceError(RuntimeError):
    """The local calculation process could not return its JSON contract."""


def normalize_tickers(tickers: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in tickers:
        ticker = str(value or "").strip().upper()
        if not TICKER_RE.fullmatch(ticker):
            raise ValueError(f"invalid ticker: {value!r}")
        if ticker not in seen:
            seen.add(ticker)
            normalized.append(ticker)
    if not normalized:
        raise ValueError("at least one ticker is required")
    return normalized


def calculate_portfolio_levels(
    tickers: Iterable[str],
    *,
    cache_policy: str = "only",
    lookback: int = 252,
    timeout: float = 30.0,
    analysis_root: str | Path | None = None,
    python_executable: str | Path | None = None,
) -> dict[str, Any]:
    symbols = normalize_tickers(tickers)
    if cache_policy not in VALID_CACHE_POLICIES:
        raise ValueError(f"invalid cache policy: {cache_policy}")
    if not 120 <= lookback <= 1000:
        raise ValueError("lookback must be between 120 and 1000")
    if not 0 < timeout <= 600:
        raise ValueError("timeout must be greater than 0 and no more than 600 seconds")

    root = Path(
        analysis_root
        or os.environ.get("DAILY_STOCK_ANALYSIS_ROOT")
        or DEFAULT_ANALYSIS_ROOT
    ).expanduser()
    executable = _resolve_python(root, python_executable)
    command = [
        str(executable),
        "-m",
        "src.price_levels_cli",
        *symbols,
        "--lookback",
        str(lookback),
        "--cache-policy",
        cache_policy,
        "--timeout",
        str(timeout),
        "--format",
        "json",
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout + 5,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PriceLevelsServiceError(f"price-level calculation timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise PriceLevelsServiceError(f"cannot start price-level calculator: {exc}") from exc

    try:
        payload = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "no JSON output"
        raise PriceLevelsServiceError(f"price-level calculator returned invalid JSON: {detail}") from exc

    _validate_contract(payload)
    payload["adapter"] = {
        "cache_policy": cache_policy,
        "requested_tickers": symbols,
        "exit_code": completed.returncode,
    }
    return payload


def _resolve_python(root: Path, configured: str | Path | None) -> Path:
    explicit = configured or os.environ.get("PRICE_LEVELS_PYTHON")
    if explicit:
        return Path(explicit).expanduser()
    project_python = root / ".venv" / "bin" / "python"
    return project_python if project_python.exists() else Path(sys.executable)


def _validate_contract(payload: Any) -> None:
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise PriceLevelsServiceError("price-level calculator returned an unsupported schema")
    if not isinstance(payload.get("results"), list):
        raise PriceLevelsServiceError("price-level calculator omitted results")
    required = {"ticker", "status", "support_zones", "resistance_zones", "warnings"}
    for result in payload["results"]:
        if not isinstance(result, dict) or not required.issubset(result):
            raise PriceLevelsServiceError("price-level calculator returned a malformed result")
