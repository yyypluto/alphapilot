import pandas as pd
import pytest

from backtesting import data as bt_data


def test_fetch_backtest_data_uses_fresh_cache_without_yfinance(monkeypatch, tmp_path):
    monkeypatch.setattr(bt_data, "CACHE_DIR", tmp_path)

    today = pd.Timestamp.today().normalize()
    cache_path = tmp_path / "cache_only_1y.csv"
    cached = pd.DataFrame(
        {
            "QQQ": [500.0],
            "VIX": [20.0],
            "RFR": [0.04],
        },
        index=pd.DatetimeIndex([today]),
    )
    cached.to_csv(cache_path)

    def _unexpected_import():
        raise AssertionError("yfinance should not be imported when a fresh cache exists")

    monkeypatch.setattr(bt_data, "_import_yfinance", _unexpected_import)

    out = bt_data.fetch_backtest_data(
        tickers=["QQQ"],
        years=1,
        cache_name="cache_only",
    )

    assert not out.empty
    assert list(out.columns) == ["QQQ", "VIX", "RFR"]
    assert float(out.iloc[-1]["QQQ"]) == 500.0


def test_fetch_backtest_data_uses_tickflow_for_cn_symbols(monkeypatch, tmp_path):
    monkeypatch.setattr(bt_data, "CACHE_DIR", tmp_path)

    dates = pd.date_range("2024-01-02", periods=3, freq="B")

    class _FakeKlines:
        def get(self, symbol, period, count, as_dataframe):
            assert symbol == "600000.SH"
            assert period == "1d"
            assert count >= 260
            assert as_dataframe is True
            return pd.DataFrame({"close": [10.0, 10.5, 11.0]}, index=dates)

    class _FakeClient:
        def __init__(self):
            self.klines = _FakeKlines()

    class _FakeTickFlow:
        @staticmethod
        def free():
            return _FakeClient()

    monkeypatch.setattr(bt_data, "_import_tickflow", lambda: _FakeTickFlow)

    out = bt_data.fetch_backtest_data(
        tickers=["600000.SH"],
        years=1,
        cache_name="cn_only",
        provider="tickflow",
    )

    assert list(out.columns) == ["600000.SH", "VIX", "RFR"]
    assert float(out.iloc[-1]["600000.SH"]) == 11.0
    assert float(out.iloc[-1]["VIX"]) == 20.0
    assert float(out.iloc[-1]["RFR"]) == bt_data.DEFAULT_FALLBACK_RFR


def test_fetch_backtest_data_uses_tickflow_api_key_when_present(monkeypatch, tmp_path):
    monkeypatch.setattr(bt_data, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("TICKFLOW_API_KEY", "test-key")

    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    captured = {}

    class _FakeKlines:
        def get(self, symbol, period, count, as_dataframe):
            return pd.DataFrame({"close": [9.8, 10.1]}, index=dates)

    class _FakeTickFlow:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.klines = _FakeKlines()

        @staticmethod
        def free():
            raise AssertionError("free client should not be used when TICKFLOW_API_KEY is set")

    monkeypatch.setattr(bt_data, "_import_tickflow", lambda: _FakeTickFlow)

    out = bt_data.fetch_backtest_data(
        tickers=["600000.SH"],
        years=1,
        cache_name="cn_auth",
        provider="tickflow",
    )

    assert captured["api_key"] == "test-key"
    assert float(out.iloc[-1]["600000.SH"]) == 10.1


def test_fetch_backtest_data_uses_akshare_for_cn_index_symbols(monkeypatch, tmp_path):
    monkeypatch.setattr(bt_data, "CACHE_DIR", tmp_path)

    dates = pd.date_range("2024-01-02", periods=3, freq="B")

    class _FakeAkShare:
        @staticmethod
        def index_zh_a_hist(symbol, period, start_date, end_date):
            assert symbol == "000922"
            assert period == "daily"
            return pd.DataFrame({"日期": dates, "收盘": [1000.0, 1010.0, 1025.0]})

    monkeypatch.setattr(bt_data, "_import_akshare", lambda: _FakeAkShare)
    monkeypatch.setattr(
        bt_data,
        "_import_tickflow",
        lambda: (_ for _ in ()).throw(AssertionError("tickflow should not be used for A-share indices")),
    )

    out = bt_data.fetch_backtest_data(
        tickers=["000922.SH"],
        years=5,
        cache_name="cn_index",
        provider="auto",
    )

    assert list(out.columns) == ["000922.SH", "VIX", "RFR"]
    assert float(out.iloc[-1]["000922.SH"]) == 1025.0
    assert float(out.iloc[-1]["VIX"]) == bt_data.DEFAULT_FALLBACK_VIX


def test_fetch_backtest_data_auto_rejects_mixed_cn_index_and_cn_stock():
    with pytest.raises(RuntimeError, match="AkShare"):
        bt_data.fetch_backtest_data(
            tickers=["000922.SH", "600000.SH"],
            years=1,
            provider="auto",
        )


def test_fetch_backtest_data_auto_rejects_mixed_markets():
    with pytest.raises(RuntimeError, match="混合"):
        bt_data.fetch_backtest_data(
            tickers=["600000.SH", "QQQ"],
            years=1,
            provider="auto",
        )


def test_fetch_backtest_data_yfinance_include_ohlc_scales_by_adj_factor(monkeypatch, tmp_path):
    monkeypatch.setattr(bt_data, "CACHE_DIR", tmp_path)
    dates = pd.date_range("2024-01-02", periods=2, freq="B")

    columns = pd.MultiIndex.from_tuples(
        [
            ("Adj Close", "QQQ"),
            ("Adj Close", "^VIX"),
            ("Adj Close", "^IRX"),
            ("Close", "QQQ"),
            ("Close", "^VIX"),
            ("Close", "^IRX"),
            ("Open", "QQQ"),
            ("High", "QQQ"),
            ("Low", "QQQ"),
        ]
    )
    # Adj Close is 0.5x Close on day 1 (e.g. split/dividend factor), 1.0x on day 2
    raw = pd.DataFrame(
        [
            [100.0, 15.0, 4.0, 200.0, 15.0, 4.0, 196.0, 204.0, 194.0],
            [105.0, 16.0, 4.1, 105.0, 16.0, 4.1, 102.0, 106.0, 101.0],
        ],
        index=dates,
        columns=columns,
    )

    class _FakeYF:
        @staticmethod
        def download(*args, **kwargs):
            return raw

    monkeypatch.setattr(bt_data, "_import_yfinance", lambda: _FakeYF)

    out = bt_data.fetch_backtest_data(
        tickers=["QQQ"],
        years=1,
        cache_name="yf_ohlc",
        provider="yfinance",
        include_ohlc=True,
    )

    assert "QQQ__open" in out.columns
    assert "QQQ__high" in out.columns
    assert "QQQ__low" in out.columns
    assert float(out.iloc[0]["QQQ__open"]) == pytest.approx(98.0)
    assert float(out.iloc[0]["QQQ__high"]) == pytest.approx(102.0)
    assert float(out.iloc[0]["QQQ__low"]) == pytest.approx(97.0)
    assert float(out.iloc[1]["QQQ__open"]) == pytest.approx(102.0)
    assert (tmp_path / "yf_ohlc_ohlc_1y.csv").exists()
    assert bt_data.extract_primary_tickers(out.columns) == ["QQQ"]


def test_fetch_backtest_data_cn_providers_include_ohlc(monkeypatch, tmp_path):
    monkeypatch.setattr(bt_data, "CACHE_DIR", tmp_path)
    dates = pd.date_range("2024-01-02", periods=2, freq="B")

    class _FakeKlines:
        def get(self, symbol, period, count, as_dataframe):
            return pd.DataFrame(
                {
                    "open": [9.9, 10.2],
                    "high": [10.3, 10.6],
                    "low": [9.8, 10.1],
                    "close": [10.0, 10.5],
                },
                index=dates,
            )

    class _FakeClient:
        klines = _FakeKlines()

    class _FakeTickFlow:
        @staticmethod
        def free():
            return _FakeClient()

    class _FakeAkShare:
        @staticmethod
        def index_zh_a_hist(symbol, period, start_date, end_date):
            return pd.DataFrame(
                {
                    "日期": dates,
                    "开盘": [995.0, 1005.0],
                    "最高": [1015.0, 1030.0],
                    "最低": [990.0, 1002.0],
                    "收盘": [1000.0, 1020.0],
                }
            )

    monkeypatch.setattr(bt_data, "_import_tickflow", lambda: _FakeTickFlow)
    monkeypatch.setattr(bt_data, "_import_akshare", lambda: _FakeAkShare)

    tf_out = bt_data.fetch_backtest_data(
        tickers=["600000.SH"],
        years=1,
        cache_name="tf_ohlc",
        provider="tickflow",
        include_ohlc=True,
    )
    assert float(tf_out.iloc[1]["600000.SH__open"]) == pytest.approx(10.2)

    ak_out = bt_data.fetch_backtest_data(
        tickers=["000922.SH"],
        years=5,
        cache_name="ak_ohlc",
        provider="akshare",
        include_ohlc=True,
    )
    assert float(ak_out.iloc[1]["000922.SH__open"]) == pytest.approx(1005.0)
