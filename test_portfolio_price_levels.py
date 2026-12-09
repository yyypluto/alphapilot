from __future__ import annotations

import json
import subprocess

import pytest

from portfolio_ledger.price_levels import (
    PriceLevelsServiceError,
    calculate_portfolio_levels,
    normalize_tickers,
)


def contract(*, status: str = "ok") -> dict:
    return {
        "schema_version": "price-levels.v1",
        "generated_at": "2026-08-04T00:00:00Z",
        "as_of": "2026-08-03",
        "source": "daily_stock_analysis",
        "lookback": 252,
        "status": status,
        "results": [
            {
                "ticker": "MU",
                "status": status,
                "support_zones": [],
                "resistance_zones": [],
                "warnings": [],
            }
        ],
        "warnings": [],
        "errors": [],
    }


def test_adapter_invokes_narrow_cli_without_portfolio_details(monkeypatch, tmp_path):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(command, 0, json.dumps(contract()), "")

    monkeypatch.setattr("portfolio_ledger.price_levels.subprocess.run", fake_run)
    payload = calculate_portfolio_levels(
        ["mu", "MU"],
        cache_policy="only",
        analysis_root=tmp_path,
        python_executable="/safe/python",
    )

    command = captured["command"]
    assert command[:4] == ["/safe/python", "-m", "src.price_levels_cli", "MU"]
    assert command[command.index("--cache-policy") + 1] == "only"
    assert payload["adapter"]["requested_tickers"] == ["MU"]
    serialized = " ".join(command).lower() + json.dumps(payload).lower()
    for private_field in ("account", "quantity", "cost", "margin", "financing"):
        assert private_field not in serialized


def test_adapter_preserves_insufficient_data_from_exit_one(monkeypatch, tmp_path):
    payload = contract(status="insufficient_data")
    monkeypatch.setattr(
        "portfolio_ledger.price_levels.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, json.dumps(payload), ""),
    )
    result = calculate_portfolio_levels(
        ["MU"], analysis_root=tmp_path, python_executable="/safe/python"
    )
    assert result["results"][0]["status"] == "insufficient_data"
    assert result["adapter"]["exit_code"] == 1


def test_adapter_rejects_invalid_json(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "portfolio_ledger.price_levels.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 3, "not-json", "dependency missing"),
    )
    with pytest.raises(PriceLevelsServiceError, match="invalid JSON"):
        calculate_portfolio_levels(
            ["MU"], analysis_root=tmp_path, python_executable="/safe/python"
        )


def test_adapter_maps_timeout(monkeypatch, tmp_path):
    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 5)

    monkeypatch.setattr("portfolio_ledger.price_levels.subprocess.run", timeout)
    with pytest.raises(PriceLevelsServiceError, match="timed out"):
        calculate_portfolio_levels(
            ["MU"], timeout=5, analysis_root=tmp_path, python_executable="/safe/python"
        )


@pytest.mark.parametrize("ticker", ["MU;cat", "../../secret", "", "A B"])
def test_ticker_validation_rejects_shell_or_path_input(ticker):
    with pytest.raises(ValueError):
        normalize_tickers([ticker])
