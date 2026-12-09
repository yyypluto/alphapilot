from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import urlsplit

from portfolio_ledger.calculator import apply_prices, compute_positions, summarize_positions

from .models import AdvisorOverview, SourceStatus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QALAB_ROOT = Path.home() / "Projects" / "test_python" / "quant_agent_lab"
DEFAULT_DSA_ROOT = Path.home() / "Projects" / "data_analysis_stock" / "daily_stock_analysis"


@dataclass(frozen=True)
class AdvisorConfig:
    ledger_db: Path = PROJECT_ROOT / "data" / "portfolio_ledger.db"
    backtest_db: Path = PROJECT_ROOT / "backtesting" / "data" / "backtest_history.db"
    qalab_root: Path = DEFAULT_QALAB_ROOT
    dsa_root: Path = DEFAULT_DSA_ROOT
    ai_service_url: str = ""

    @classmethod
    def from_env(cls) -> "AdvisorConfig":
        return cls(
            ledger_db=Path(os.getenv("ALPHAPILOT_LEDGER_DB", cls.ledger_db)).expanduser(),
            backtest_db=Path(os.getenv("ALPHAPILOT_BACKTEST_DB", cls.backtest_db)).expanduser(),
            qalab_root=Path(os.getenv("ALPHAPILOT_QALAB_ROOT", DEFAULT_QALAB_ROOT)).expanduser(),
            dsa_root=Path(os.getenv("ALPHAPILOT_DSA_ROOT", DEFAULT_DSA_ROOT)).expanduser(),
            ai_service_url=os.getenv("ALPHAPILOT_AI_SERVICE_URL", "").strip(),
        )


def _connect_readonly(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=1)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _read_json(path: Path, *, max_bytes: int = 5_000_000) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"Unreadable evidence file: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid evidence file: {path.name}")
    return payload


def _read_ledger(path: Path, today: date) -> tuple[dict[str, Any], list[dict[str, Any]], list[SourceStatus]]:
    empty_summary = {
        "open_position_count": 0,
        "priced_position_count": 0,
        "valuation_coverage": 0.0,
        "total_cost": 0.0,
        "total_market_value": 0.0,
        "unrealized_pnl": 0.0,
        "realized_pnl": 0.0,
        "dividends": 0.0,
        "total_pnl": 0.0,
        "valuation_as_of": "",
    }
    if not path.is_file():
        return empty_summary, [], [
            SourceStatus("ledger", "个人账本", "unavailable", "未找到本地账本", str(path)),
            SourceStatus("prices", "行情缓存", "unavailable", "暂无本地估值数据"),
        ]

    try:
        with closing(_connect_readonly(path)) as connection:
            transaction_rows = connection.execute(
                "SELECT rowid AS _rowid, * FROM transactions ORDER BY trade_date, created_at, rowid"
            ).fetchall()
            price_rows = connection.execute(
                "SELECT * FROM market_prices ORDER BY ticker, fetched_at DESC, as_of_date DESC"
            ).fetchall()
    except (sqlite3.Error, OSError) as exc:
        return empty_summary, [], [
            SourceStatus("ledger", "个人账本", "invalid", "账本暂时不可读", type(exc).__name__),
            SourceStatus("prices", "行情缓存", "invalid", "无法读取估值缓存"),
        ]

    latest_prices: dict[str, dict[str, Any]] = {}
    for row in price_rows:
        item = dict(row)
        latest_prices.setdefault(str(item["ticker"]).upper(), item)
    price_map = {ticker: float(item["price"]) for ticker, item in latest_prices.items()}
    positions = [position for position in apply_prices(compute_positions([dict(row) for row in transaction_rows]), price_map) if position.get("open")]
    raw_summary = summarize_positions(positions)
    priced_count = sum(bool(position.get("last_price")) for position in positions)
    open_count = len(positions)
    total_value = float(raw_summary.get("total_market_value") or 0)
    priced_unrealized = sum(
        float(position.get("unrealized_pnl") or 0)
        for position in positions
        if position.get("last_price")
    )
    raw_summary["unrealized_pnl"] = priced_unrealized
    raw_summary["total_pnl"] = priced_unrealized + float(raw_summary.get("realized_pnl") or 0) + float(raw_summary.get("dividends") or 0)
    valuation_dates = [
        parsed
        for ticker, item in latest_prices.items()
        if ticker in {str(position.get("ticker") or "").upper() for position in positions}
        for parsed in [_parse_date(str(item.get("as_of_date") or ""))]
        if parsed
    ]
    valuation_as_of = max(valuation_dates).isoformat() if valuation_dates else ""
    oldest_valuation = min(valuation_dates) if valuation_dates else None
    stale = bool(oldest_valuation and (today - oldest_valuation).days > 4)
    coverage = priced_count / open_count if open_count else 0.0

    position_views: list[dict[str, Any]] = []
    for position in positions:
        market_value = float(position.get("market_value") or 0)
        weight = market_value / total_value if total_value and position.get("last_price") else None
        flags: list[str] = []
        if not position.get("last_price"):
            flags.append("缺少估值")
        if weight is not None and weight >= 0.35:
            flags.append("集中度较高")
        if position.get("last_price") and float(position.get("unrealized_pnl_pct") or 0) <= -10:
            flags.append("回撤需复核")
        if float(position.get("quantity") or 0) < 0:
            flags.append("空头敞口")
        position_views.append(
            {
                "ticker": str(position.get("ticker") or ""),
                "market_value": market_value if position.get("last_price") else None,
                "weight": weight,
                "pnl_pct": float(position.get("unrealized_pnl_pct") or 0) if position.get("last_price") else None,
                "last_price": float(position.get("last_price") or 0) or None,
                "flags": flags,
            }
        )
    position_views.sort(key=lambda item: (not bool(item["flags"]), -(item["weight"] or 0), item["ticker"]))

    summary = {**empty_summary, **raw_summary}
    summary.update(
        {
            "open_position_count": open_count,
            "priced_position_count": priced_count,
            "valuation_coverage": coverage,
            "valuation_as_of": valuation_as_of,
            "transaction_count": len(transaction_rows),
            "valuation_partial": 0 < priced_count < open_count,
        }
    )
    ledger_state = "ok" if transaction_rows else "empty"
    price_state = "ok" if coverage == 1 and not stale else "warning" if price_rows else "empty"
    statuses = [
        SourceStatus("ledger", "个人账本", ledger_state, f"{len(transaction_rows)} 笔交易 · {open_count} 个持仓"),
        SourceStatus(
            "prices",
            "行情缓存",
            price_state,
            f"{priced_count}/{open_count} 个持仓已估值",
            "部分估值或缓存超过 4 天" if coverage < 1 or stale else "全部持仓已有本地价格",
            valuation_as_of,
        ),
    ]
    return summary, position_views, statuses


def _read_backtests(path: Path, limit: int = 5) -> tuple[list[dict[str, Any]], SourceStatus]:
    if not path.is_file():
        return [], SourceStatus("backtests", "美股回测", "unavailable", "未找到回测历史")
    try:
        with closing(_connect_readonly(path)) as connection:
            rows = connection.execute(
                """
                SELECT id, strategy_name, total_return, cagr, max_drawdown, sharpe_ratio, created_at
                FROM backtest_history
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    except (sqlite3.Error, OSError) as exc:
        return [], SourceStatus("backtests", "美股回测", "invalid", "回测历史暂时不可读", type(exc).__name__)
    backtests = [dict(row) for row in rows]
    state = "ok" if backtests else "empty"
    as_of = str(backtests[0].get("created_at") or "")[:10] if backtests else ""
    return backtests, SourceStatus("backtests", "美股回测", state, f"{len(backtests)} 条最近记录" if backtests else "暂无回测记录", as_of=as_of)


def _read_ashare(root: Path) -> tuple[dict[str, Any], SourceStatus]:
    result = {
        "snapshot_id": "",
        "snapshot_status": "unavailable",
        "snapshot_range": "",
        "promoted_factors": [],
        "research_status": "unavailable",
        "strategy_admitted": False,
        "formal_backtest_count": 0,
    }
    refs_path = root / "data" / "ashare" / "refs" / "latest.json"
    if not refs_path.is_file():
        return result, SourceStatus("ashare", "A 股研究", "unavailable", "未找到 qalab 研究证据")
    try:
        reference = _read_json(refs_path, max_bytes=50_000)
        snapshot_id = str(reference.get("snapshot_id") or "")
        manifest_path = root / "data" / "ashare" / str(reference.get("manifest") or "")
        manifest_path = manifest_path.resolve()
        snapshot_root = (root / "data" / "ashare" / "snapshots").resolve()
        if snapshot_root not in manifest_path.parents:
            raise ValueError("Snapshot manifest escapes qalab root")
        manifest = _read_json(manifest_path)
        decisions = sorted((root / "runs" / "ashare").glob("factor_batch_*/promotion_decision.json"), key=lambda item: item.stat().st_mtime)
        decision = _read_json(decisions[-1], max_bytes=500_000) if decisions else {}
        backtest_runs = [path for path in (root / "runs" / "ashare").glob("backtest_*") if path.is_dir()]
        config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
        quality = manifest.get("quality") if isinstance(manifest.get("quality"), dict) else {}
        promoted = [
            str(item.get("factor_id"))
            for item in decision.get("promoted_factors", [])
            if isinstance(item, dict) and item.get("factor_id")
        ]
        result.update(
            {
                "snapshot_id": snapshot_id,
                "snapshot_status": str(quality.get("status") or manifest.get("readiness") or "unknown"),
                "snapshot_range": f"{config.get('start_date', '?')} — {config.get('end_date', '?')}",
                "promoted_factors": promoted,
                "research_status": str(decision.get("status") or "unavailable"),
                "strategy_admitted": False,
                "formal_backtest_count": len(backtest_runs),
            }
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return result, SourceStatus("ashare", "A 股研究", "invalid", "研究证据暂时不可读", type(exc).__name__)

    state = "ok" if result["snapshot_status"] == "passed" else "warning"
    headline = f"快照通过 · {len(result['promoted_factors'])} 个因子晋级"
    detail = "尚无正式策略回测或策略准入，仅限研究使用" if not result["strategy_admitted"] else "策略已完成准入"
    return result, SourceStatus("ashare", "A 股研究", state, headline, detail, result["snapshot_range"].split(" — ")[-1])


def _ai_status(config: AdvisorConfig) -> SourceStatus:
    project_ready = (config.dsa_root / "api" / "v1" / "endpoints" / "agent.py").is_file()
    if not config.ai_service_url:
        return SourceStatus(
            "ai",
            "AI 投顾",
            "unchecked" if project_ready else "unavailable",
            "分析服务已安装，尚未连接" if project_ready else "未找到分析服务",
            "TODAY 不会自动调用模型",
        )
    parsed = urlsplit(config.ai_service_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return SourceStatus("ai", "AI 投顾", "invalid", "服务地址无效", "TODAY 不会自动调用模型")
    origin = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        origin += f":{parsed.port}"
    return SourceStatus("ai", "AI 投顾", "unchecked", f"已配置 {origin}", "连接未检测，证据尚未发送")


def _build_actions(summary: dict[str, Any], positions: list[dict[str, Any]], ashare: dict[str, Any], backtests: list[dict[str, Any]]) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    if summary.get("open_position_count") and summary.get("valuation_coverage", 0) < 1:
        actions.append({"level": "high", "title": "补齐持仓估值", "detail": "部分持仓没有本地价格，组合市值和未实现盈亏仅供局部参考。", "workspace": "PORTFOLIO"})
    concentrated = [item["ticker"] for item in positions if item.get("weight") is not None and item["weight"] >= 0.35]
    if concentrated:
        actions.append({"level": "medium", "title": "复核集中度", "detail": f"{', '.join(concentrated[:3])} 占已估值组合比例较高；先核对风险预算，不自动交易。", "workspace": "PORTFOLIO"})
    if not backtests:
        actions.append({"level": "low", "title": "建立回测基线", "detail": "当前没有可引用的美股策略回测记录。", "workspace": "BACKTEST"})
    if not ashare.get("strategy_admitted"):
        actions.append({"level": "info", "title": "保持 A 股研究隔离", "detail": "因子晋级不等于策略可交易；正式回测与准入完成前仅展示研究证据。", "workspace": "TODAY"})
    if not actions:
        actions.append({"level": "info", "title": "今日无数据阻塞", "detail": "继续按既定规则复核组合与研究证据，不自动生成交易指令。", "workspace": "TODAY"})
    return actions


def _build_ai_payload(summary: dict[str, Any], positions: list[dict[str, Any]], ashare: dict[str, Any], backtests: list[dict[str, Any]], now: datetime) -> dict[str, Any]:
    total_value = float(summary.get("total_market_value") or 0)
    return {
        "schema": "alphapilot-advisor-evidence.v1",
        "generated_at": now.astimezone(timezone.utc).isoformat(),
        "privacy": "Aggregated read-only evidence; no account identifiers, quantities, transactions, notes, or database paths.",
        "portfolio": {
            "open_positions": int(summary.get("open_position_count") or 0),
            "valuation_coverage": round(float(summary.get("valuation_coverage") or 0), 4),
            "total_market_value": round(total_value, 2) if summary.get("valuation_coverage") == 1 else None,
            "positions": [
                {
                    "ticker": item["ticker"],
                    "weight": round(item["weight"], 4) if item.get("weight") is not None else None,
                    "unrealized_pnl_pct": round(item["pnl_pct"], 2) if item.get("pnl_pct") is not None else None,
                    "risk_flags": list(item.get("flags") or []),
                }
                for item in positions
            ],
        },
        "research": {
            "ashare_snapshot_status": ashare.get("snapshot_status"),
            "ashare_promoted_factors": list(ashare.get("promoted_factors") or []),
            "ashare_strategy_admitted": bool(ashare.get("strategy_admitted")),
            "recent_us_backtests": [
                {
                    "strategy": row.get("strategy_name"),
                    "total_return_ratio": row.get("total_return"),
                    "max_drawdown_ratio": row.get("max_drawdown"),
                    "sharpe_ratio": row.get("sharpe_ratio"),
                    "created_at": str(row.get("created_at") or ""),
                }
                for row in backtests[:3]
            ],
        },
    }


def load_advisor_overview(config: AdvisorConfig | None = None, now: datetime | None = None) -> AdvisorOverview:
    config = config or AdvisorConfig.from_env()
    now = now or datetime.now(timezone.utc)
    summary, positions, ledger_statuses = _read_ledger(config.ledger_db, now.date())
    backtests, backtest_status = _read_backtests(config.backtest_db)
    ashare, ashare_status = _read_ashare(config.qalab_root)
    statuses = [*ledger_statuses, backtest_status, ashare_status, _ai_status(config)]
    actions = _build_actions(summary, positions, ashare, backtests)
    return AdvisorOverview(
        summary=summary,
        positions=positions,
        statuses=statuses,
        backtests=backtests,
        ashare=ashare,
        actions=actions,
        ai_payload=_build_ai_payload(summary, positions, ashare, backtests, now),
    )
