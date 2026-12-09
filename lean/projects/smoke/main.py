from AlgorithmImports import *


class SmokeAlgorithm(QCAlgorithm):
    def initialize(self):
        start_date = self._get_date_parameter("start_date", (2024, 1, 1))
        end_date = self._get_date_parameter("end_date", (2024, 1, 10))
        initial_cash = self._get_int_parameter("initial_cash", 100000)

        self.set_start_date(*start_date)
        self.set_end_date(*end_date)
        self.set_cash(initial_cash)

    def on_data(self, data):
        pass

    def _get_date_parameter(self, name, default):
        raw = self.get_parameter(name)
        if not raw:
            return default
        year, month, day = [int(part) for part in raw.split("-")]
        return year, month, day

    def _get_int_parameter(self, name, default):
        raw = self.get_parameter(name)
        if not raw:
            return default
        return int(raw)
