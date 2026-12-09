from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

import app
import utils


def _ohlcv_frame(close: float = 100.0) -> pd.DataFrame:
    index = pd.to_datetime(["2026-08-03", "2026-08-04"])
    return pd.DataFrame(
        {
            "Open": [close - 1, close],
            "High": [close + 1, close + 2],
            "Low": [close - 2, close - 1],
            "Close": [close, close + 1],
            "Volume": [1000, 1100],
        },
        index=index,
    )


def _chart_payload(close: float = 100.0) -> dict:
    return {
        "chart": {
            "result": [
                {
                    "timestamp": [1785715200, 1785801600],
                    "indicators": {
                        "quote": [
                            {
                                "open": [close - 1, close],
                                "high": [close + 1, close + 2],
                                "low": [close - 2, close - 1],
                                "close": [close, close + 1],
                                "volume": [1000, 1100],
                            }
                        ]
                    },
                }
            ]
        }
    }


def test_fetch_from_yfinance_returns_ohlcv_when_download_returns_single_level_columns(monkeypatch):
    monkeypatch.setattr(utils.yf, "download", lambda *args, **kwargs: _ohlcv_frame())

    result = utils._fetch_from_yfinance("VOO", period="1y")

    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_fetch_from_yfinance_returns_ohlcv_when_download_returns_multiindex_columns(monkeypatch):
    single = _ohlcv_frame()
    multi = single.copy()
    multi.columns = pd.MultiIndex.from_product([single.columns, ["VOO"]])
    monkeypatch.setattr(utils.yf, "download", lambda *args, **kwargs: multi)

    result = utils._fetch_from_yfinance("VOO", period="1y")

    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def test_fetch_from_yahoo_chart_api_retries_after_429_with_crumb():
    session = _FakeSession(
        [
            _FakeResponse(429),
            _FakeResponse(200, text="crumb-fixture"),
            _FakeResponse(200, _chart_payload()),
        ]
    )

    result = utils._fetch_from_yahoo_chart_api("VOO", period="1y", session=session)

    assert result["Close"].iloc[-1] == 101.0


def test_fetch_from_yahoo_chart_api_retries_after_network_exception():
    session = _FakeSession([TimeoutError("temporary timeout"), _FakeResponse(200, _chart_payload())])

    result = utils._fetch_from_yahoo_chart_api("VOO", period="1y", session=session)

    assert result["Close"].iloc[-1] == 101.0


def test_missing_local_snapshot_does_not_fetch_network(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils._get_stock_data_for_ticker.clear()
    calls = {"count": 0}
    monkeypatch.setattr(utils, "_fetch_from_yahoo_chart_api", lambda *args, **kwargs: None)

    def flaky_yfinance(*args, **kwargs):
        calls["count"] += 1
        return None if calls["count"] == 1 else _ohlcv_frame()

    monkeypatch.setattr(utils, "_fetch_from_yfinance", flaky_yfinance)

    with pytest.raises(utils.MarketDataUnavailable):
        utils._get_stock_data_for_ticker("VOO", "1y")

    with pytest.raises(utils.MarketDataUnavailable):
        utils._get_stock_data_for_ticker("VOO", "1y")

    assert calls["count"] == 0
    utils._get_stock_data_for_ticker.clear()


def test_ticker_lookup_uses_persistent_cache_without_network(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils._get_stock_data_for_ticker.clear()
    utils.save_market_data_cache("VOO", "1y", _ohlcv_frame(close=10.0))
    monkeypatch.setattr(
        utils,
        "_fetch_from_yahoo_chart_api",
        lambda *args, **kwargs: pytest.fail("network fetch should not run for a cached ticker"),
    )

    result = utils._get_stock_data_for_ticker("VOO", "1y")

    assert result["Close"].iloc[-1] == 11.0
    utils._get_stock_data_for_ticker.clear()


def test_local_snapshot_uses_vix_six_month_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils.save_market_data_cache("^VIX", "6mo", _ohlcv_frame(close=20.0))
    monkeypatch.setattr(
        utils,
        "_fetch_from_yahoo_chart_api",
        lambda *args, **kwargs: pytest.fail("local snapshot loading must not use the network"),
    )

    result = utils.load_cached_stock_data(["^VIX"], period="2y")

    assert set(result) == {"^VIX"}
    assert result["^VIX"]["Close"].iloc[-1] == 21.0


def test_force_refresh_bypasses_and_updates_persistent_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils._get_stock_data_for_ticker.clear()
    utils.save_market_data_cache("VOO", "1y", _ohlcv_frame(close=10.0))
    calls = {"count": 0}

    def fresh_chart(*args, **kwargs):
        calls["count"] += 1
        return _ohlcv_frame(close=30.0)

    monkeypatch.setattr(utils, "_fetch_from_yahoo_chart_api", fresh_chart)
    monkeypatch.setattr(utils, "_fetch_from_yfinance", lambda *args, **kwargs: None)

    refreshed = utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)
    utils._get_stock_data_for_ticker.clear()
    cached = utils._get_stock_data_for_ticker("VOO", "1y")

    assert calls["count"] == 1
    assert refreshed["Close"].iloc[-1] == 31.0
    assert cached["Close"].iloc[-1] == 31.0
    utils._get_stock_data_for_ticker.clear()


def test_force_refresh_is_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils._get_stock_data_for_ticker.clear()
    calls = {"count": 0}

    def fresh_chart(*args, **kwargs):
        calls["count"] += 1
        return _ohlcv_frame(close=40.0 + calls["count"])

    monkeypatch.setattr(utils, "_fetch_from_yahoo_chart_api", fresh_chart)
    monkeypatch.setattr(utils, "_fetch_from_yfinance", lambda *args, **kwargs: None)

    first = utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)
    second = utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)

    assert calls["count"] == 2
    assert first["Close"].iloc[-1] == 42.0
    assert second["Close"].iloc[-1] == 43.0
    utils._get_stock_data_for_ticker.clear()


def test_failed_force_refresh_uses_short_negative_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils._get_stock_data_for_ticker.clear()
    current_time = {"value": 1_000.0}
    monkeypatch.setattr(utils.time, "time", lambda: current_time["value"])
    calls = {"chart": 0, "yfinance": 0}

    def failing_chart(*args, **kwargs):
        calls["chart"] += 1
        return None

    def failing_yfinance(*args, **kwargs):
        calls["yfinance"] += 1
        return None

    monkeypatch.setattr(utils, "_fetch_from_yahoo_chart_api", failing_chart)
    monkeypatch.setattr(utils, "_fetch_from_yfinance", failing_yfinance)

    with pytest.raises(utils.MarketDataUnavailable):
        utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)

    assert calls == {"chart": 1, "yfinance": 1}

    current_time["value"] += 60
    with pytest.raises(utils.MarketDataUnavailable):
        utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)

    assert calls == {"chart": 1, "yfinance": 1}

    current_time["value"] += 300
    with pytest.raises(utils.MarketDataUnavailable):
        utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)

    assert calls == {"chart": 2, "yfinance": 2}
    utils._get_stock_data_for_ticker.clear()


def test_failed_force_refresh_preserves_persistent_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "MARKET_DATA_CACHE_DIR", tmp_path)
    utils._get_stock_data_for_ticker.clear()
    utils.save_market_data_cache("VOO", "1y", _ohlcv_frame(close=10.0))
    monkeypatch.setattr(utils, "_fetch_from_yahoo_chart_api", lambda *args, **kwargs: None)
    monkeypatch.setattr(utils, "_fetch_from_yfinance", lambda *args, **kwargs: None)

    with pytest.raises(utils.MarketDataUnavailable):
        utils._get_stock_data_for_ticker("VOO", "1y", force_refresh=True)

    utils._get_stock_data_for_ticker.clear()
    cached = utils._get_stock_data_for_ticker("VOO", "1y")
    assert cached["Close"].iloc[-1] == 11.0
    utils._get_stock_data_for_ticker.clear()


@pytest.fixture
def isolated_market_loader(monkeypatch):
    def clear_cache():
        for cached_fn_name in ("_load_local_market_snapshot", "_fetch_market_daily_cached"):
            cached_fn = getattr(app, cached_fn_name, None)
            if cached_fn is not None and hasattr(cached_fn, "clear"):
                cached_fn.clear()

    clear_cache()
    monkeypatch.setattr(app, "TARGET_ETFS", ["AAA"])
    monkeypatch.setattr(app, "MACRO_TICKERS", ["BBB"])
    monkeypatch.setattr(app, "L1_TICKERS", [])
    monkeypatch.setattr("portfolio_ledger.market_data.portfolio_tickers", lambda store: [])
    monkeypatch.setattr("portfolio_ledger.store.LedgerStore", lambda: object())
    monkeypatch.setattr(app, "_append_debug_log", lambda payload: None)
    yield
    clear_cache()


def _market_daily_for(ticker: str, close: float) -> pd.DataFrame:
    today = dt.date.today()
    return pd.DataFrame(
        {
            "date": [today - dt.timedelta(days=1), today],
            "ticker": [ticker, ticker],
            "close": [close, close + 1],
        }
    )


def test_page_open_uses_partial_local_snapshot_without_network(isolated_market_loader, monkeypatch):
    monkeypatch.setattr(
        app,
        "load_cached_stock_data",
        lambda tickers, period: {"AAA": _ohlcv_frame(close=10.0)},
    )
    monkeypatch.setattr(
        app,
        "fetch_market_daily",
        lambda *args, **kwargs: pytest.fail("DB fetch should not run during page-open load"),
    )
    monkeypatch.setattr(
        app,
        "get_stock_data",
        lambda *args, **kwargs: pytest.fail("API fetch should not run during page-open load"),
    )

    stock_data, pivot_close, source = app.load_market_data("2y")

    assert set(stock_data) == {"AAA"}
    assert list(pivot_close.columns) == ["AAA"]
    assert "LOCAL" in source


def test_explicit_refresh_fetches_missing_tickers_and_persists_results(isolated_market_loader, monkeypatch):
    persisted = []
    monkeypatch.setattr(app, "load_cached_stock_data", lambda tickers, period: {})
    monkeypatch.setattr(app, "fetch_market_daily", lambda tickers, start: _market_daily_for("AAA", 10.0))

    def fake_get_stock_data(tickers, period, force_refresh=False):
        assert tickers == ["BBB"]
        assert force_refresh is True
        return {"BBB": _ohlcv_frame(close=20.0)}

    monkeypatch.setattr(app, "get_stock_data", fake_get_stock_data)
    monkeypatch.setattr(
        app,
        "save_market_data_cache",
        lambda ticker, period, frame: persisted.append((ticker, period, frame.copy())),
    )

    stock_data, pivot_close, source = app.load_market_data("2y", refresh=True)

    assert set(stock_data) == {"AAA", "BBB"}
    assert list(pivot_close.columns) == ["AAA", "BBB"]
    assert {item[0] for item in persisted} == {"AAA", "BBB"}
    assert "API" in source


def test_market_db_refresh_has_short_ttl_cache(isolated_market_loader, monkeypatch):
    calls = {"count": 0}

    def fake_fetch(tickers, start):
        calls["count"] += 1
        return _market_daily_for("AAA", 10.0)

    monkeypatch.setattr(app, "fetch_market_daily", fake_fetch)

    first = app._fetch_market_daily_cached(("AAA", "BBB"), "2025-08-06")
    second = app._fetch_market_daily_cached(("AAA", "BBB"), "2025-08-06")

    assert calls["count"] == 1
    pd.testing.assert_frame_equal(first, second)
