import pandas as pd

import premium_calculator


def test_default_universe_excludes_lof():
    assert "161128" not in premium_calculator.ETF_CONFIG
    assert all(
        config.get("fund_type") == "etf"
        for config in premium_calculator.ETF_CONFIG.values()
    )


def test_realtime_price_uses_etf_endpoint_only(monkeypatch):
    class FakeAkShare:
        etf_calls = 0
        lof_calls = 0

        def fund_etf_spot_em(self):
            self.etf_calls += 1
            return pd.DataFrame({"代码": ["513100"], "最新价": [1.234]})

        def fund_lof_spot_em(self):
            self.lof_calls += 1
            raise AssertionError("LOF endpoint must not be called")

    fake_akshare = FakeAkShare()
    monkeypatch.setattr(premium_calculator, "ak", fake_akshare)
    premium_calculator.get_etf_realtime_price.clear()

    prices = premium_calculator.get_etf_realtime_price(["513100"])

    assert prices == {"513100": 1.234}
    assert fake_akshare.etf_calls == 1
    assert fake_akshare.lof_calls == 0
