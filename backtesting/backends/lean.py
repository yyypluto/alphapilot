"""LEAN backend implementation."""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

from backtesting.metrics import compute_metrics
from backtesting.models import BacktestRequest, BacktestResult
from backtesting.registry import get_strategy_config


class LeanBacktestBackend:
    name = "lean"

    def __init__(self, workspace_root: Path | None = None):
        self.repo_root = Path(__file__).resolve().parents[2]
        self.workspace_root = workspace_root or self.repo_root / "lean"
        self.cli_path = self._discover_cli_path()
        self.project_map = {
            "hydra_v6": Path("algorithms/hydra_v6.py"),
        }

    def is_available(self) -> bool:
        return self.cli_path is not None and (self.workspace_root / "lean.json").exists()

    def run(self, request: BacktestRequest) -> BacktestResult:
        if self.cli_path is None:
            raise RuntimeError(
                "LEAN CLI 未安装；请先在项目虚拟环境里安装 LEAN CLI。"
            )

        config = get_strategy_config(request.strategy_key)
        project = self._resolve_project(request.strategy_key)
        output_dir = self._build_output_dir(request.strategy_key)

        end_date = date.today()
        start_date = date(end_date.year - request.years, end_date.month, min(end_date.day, 28))

        command = [
            str(self.cli_path),
            "backtest",
            project.as_posix(),
            "--lean-config",
            "lean.json",
            "--output",
            output_dir.relative_to(self.workspace_root).as_posix(),
            "--no-update",
            "--parameter",
            "start_date",
            start_date.isoformat(),
            "--parameter",
            "end_date",
            end_date.isoformat(),
            "--parameter",
            "initial_cash",
            str(int(request.initial_cash)),
        ]
        completed = subprocess.run(
            command,
            cwd=self.workspace_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            details = "\n".join(
                part for part in [completed.stdout.strip(), completed.stderr.strip()] if part
            )
            raise RuntimeError(f"LEAN backtest 失败:\n{details}")

        summary = self._load_latest_json(output_dir, "*-summary.json")
        result_payload = self._load_result_payload(output_dir)
        data_monitor = self._load_latest_json(output_dir, "data-monitor-report-*.json")

        runtime_error = summary.get("state", {}).get("RuntimeError", "")
        if runtime_error:
            raise RuntimeError(runtime_error)

        equity = self._series_from_chart(summary, "Strategy Equity", "Equity")
        benchmark_equity = self._series_from_chart(result_payload, "Benchmark", "Benchmark")

        if (
            data_monitor.get("failed-data-requests-count", 0) > 0
            and data_monitor.get("succeeded-data-requests-count", 0) == 0
            and len(equity) <= 1
        ):
            raise RuntimeError(
                "LEAN backend 已经可执行，但当前策略没有可用的本地市场数据。"
                "下一步需要把现有缓存价格转换成 LEAN Data/ 格式，或者增加一层本地自定义数据桥接。"
            )

        metrics = compute_metrics(
            equity,
            trades=[],
            benchmark=benchmark_equity if not benchmark_equity.empty else None,
        )
        data = pd.DataFrame(index=equity.index) if not equity.empty else pd.DataFrame()

        return BacktestResult(
            backend=self.name,
            strategy=config,
            data=data,
            equity=equity,
            benchmark_equity=benchmark_equity,
            benchmark_name="LEAN Benchmark" if not benchmark_equity.empty else None,
            benchmark_ticker=None,
            metrics=metrics,
            trades=[],
            raw_portfolio={
                "output_dir": str(output_dir),
                "summary": summary,
                "result_payload": result_payload,
                "stdout": completed.stdout,
            },
        )

    def _discover_cli_path(self) -> Optional[Path]:
        from_path = shutil.which("lean")
        candidates = [
            Path(from_path) if from_path else None,
            self.repo_root / "venv" / "bin" / "lean",
        ]
        for candidate in candidates:
            if candidate is not None and candidate.exists():
                return candidate
        return None

    def _resolve_project(self, strategy_key: str) -> Path:
        try:
            return self.project_map[strategy_key]
        except KeyError as exc:
            supported = ", ".join(sorted(self.project_map))
            raise RuntimeError(f"LEAN backend 目前只接了: {supported}") from exc

    def _build_output_dir(self, strategy_key: str) -> Path:
        output_dir = self.workspace_root / "backtests" / f"{strategy_key}_{uuid.uuid4().hex[:8]}"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _load_latest_json(self, output_dir: Path, pattern: str, exclude_suffix: str = "") -> dict:
        candidates = sorted(output_dir.glob(pattern), key=lambda path: path.stat().st_mtime)
        if exclude_suffix:
            candidates = [path for path in candidates if not path.name.endswith(exclude_suffix)]
        if not candidates:
            return {}
        return json.loads(candidates[-1].read_text(encoding="utf-8"))

    def _load_result_payload(self, output_dir: Path) -> dict:
        candidates = sorted(
            [
                path
                for path in output_dir.glob("*.json")
                if path.stem.isdigit()
            ],
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            return {}
        return json.loads(candidates[-1].read_text(encoding="utf-8"))

    def _series_from_chart(self, payload: dict, chart_name: str, series_name: str) -> pd.Series:
        chart = payload.get("charts", {}).get(chart_name, {})
        series = chart.get("series", {}).get(series_name, {})
        values = series.get("values", [])
        if not values:
            return pd.Series(dtype=float)

        timestamps = [pd.Timestamp(point[0], unit="s") for point in values]
        data = [float(point[1]) for point in values]
        return pd.Series(data, index=pd.DatetimeIndex(timestamps), name=series_name)
