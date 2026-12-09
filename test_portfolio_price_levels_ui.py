from __future__ import annotations

from portfolio_ledger_ui import (
    _level_observation_conditions,
    _parse_level_tickers,
    _price_level_tickers,
    _select_level_zone,
    _zone_table_rows,
)


def test_price_level_tickers_include_only_open_equities() -> None:
    snapshot = {
        "positions_from_transactions": [
            {"ticker": "MU", "open": True},
            {"ticker": "CLOSED", "open": False},
            {"ticker": "MU 260101C00100000", "open": True, "asset_type": "option"},
        ],
        "latest_asset_snapshot": [
            {"ticker": "QQQ", "quantity": 2, "asset_type": "etf"},
            {"ticker": "CASH", "quantity": 100, "asset_type": "cash"},
            {"ticker": "ZERO", "quantity": 0, "asset_type": "stock"},
        ],
    }

    assert _price_level_tickers(snapshot) == ["MU", "QQQ"]


def test_manual_ticker_parser_normalizes_and_deduplicates() -> None:
    assert _parse_level_tickers("mu, NVDA，mu\nqqq") == ["MU", "NVDA", "QQQ"]


def test_zone_table_exposes_score_basis() -> None:
    rows = _zone_table_rows(
        [
            {
                "low": 98.0,
                "high": 100.0,
                "mid": 99.0,
                "distance_pct": 2.5,
                "score": 76.2,
                "confidence": "high",
                "state": "testing",
                "touches": 3,
                "last_test": "2026-08-03",
                "invalidation_price": 97.5,
                "methods": ["pivot_low", "ma20"],
                "evidence": {
                    "score_components": {
                        "touches": 18.75,
                        "favourable_reaction": 20.0,
                        "relative_volume": 10.0,
                        "recency": 14.0,
                        "method_confluence": 13.33,
                    }
                },
            }
        ]
    )

    assert rows[0]["区域"] == "98.00 - 100.00"
    assert rows[0]["触碰分"] == 18.75
    assert rows[0]["来源"] == "pivot_low, ma20"


def test_observation_conditions_are_hidden_for_stale_results() -> None:
    stale = {
        "status": "stale",
        "support_zones": [
            {
                "low": 98,
                "high": 100,
                "invalidation_price": 97,
                "state": "active",
            }
        ],
    }
    assert _level_observation_conditions(stale) == []


def test_observation_conditions_are_neutral_not_trade_commands() -> None:
    result = {
        "status": "ok",
        "support_zones": [
            {
                "low": 98,
                "high": 100,
                "invalidation_price": 97,
                "state": "testing",
            }
        ],
        "resistance_zones": [],
    }

    conditions = _level_observation_conditions(result)
    assert "正在测试" in conditions[0]
    assert "失效观察线" in conditions[0]
    assert all(command not in conditions[0] for command in ("买入", "卖出", "补仓"))


def test_select_level_zone_prefers_nearest_zone_on_expected_side() -> None:
    zones = [
        {"mid": 480, "low": 479, "high": 481, "score": 95},
        {"mid": 490, "low": 489, "high": 491, "score": 60},
        {"mid": 500, "low": 499, "high": 501, "score": 99},
    ]

    assert _select_level_zone(zones, 495, "support")["mid"] == 490
    assert _select_level_zone(zones, 495, "resistance")["mid"] == 500


def test_select_level_zone_falls_back_to_highest_score() -> None:
    zones = [
        {"mid": 510, "low": 509, "high": 511, "score": 70},
        {"mid": 520, "low": 519, "high": 521, "score": 90},
    ]

    assert _select_level_zone(zones, 500, "support")["mid"] == 520
