#!/usr/bin/env python3
"""Daily dividend ETF MA120 + RSI14 (47/63) contrarian monitor + AI briefing + Feishu/Hermes notifier.

Standard library + requests only (no pandas/numpy), so it runs on a bare Linux server.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

TUSHARE_URL = "http://api.tushare.pro"
HTTP_TIMEOUT = 20
QODER_TIMEOUT = 90

ETFS: List[Tuple[str, str]] = [
    ("512890.SH", "红利低波50"),
    ("515100.SH", "红利低波100"),
    ("515080.SH", "招商中证红利"),
    ("510880.SH", "上证红利"),
]

RSI_PERIOD = 14
RSI_BUY = 47.0
RSI_SELL = 63.0
RULE_REMINDER = "MA120: +8%~+10% 减至50% / ≤0% 接回100%；RSI14: ≤47 买 / ≥63 卖"


def load_env() -> None:
    env_path = Path(os.environ.get("ENV_FILE") or Path(__file__).with_name(".env"))
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def shanghai_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Shanghai"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=8)))


def fmt_date(day: str) -> str:
    if len(day) == 8 and day.isdigit():
        return f"{day[:4]}-{day[4:6]}-{day[6:]}"
    return day


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def tushare_query(api_name: str, params: Dict[str, str], fields: Optional[str] = None) -> List[Dict[str, str]]:
    body: Dict[str, Any] = {
        "api_name": api_name,
        "token": os.environ["TUSHARE_TOKEN"],
        "params": params,
    }
    if fields:
        body["fields"] = fields
    resp = requests.post(TUSHARE_URL, json=body, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"Tushare {api_name} error: {payload.get('msg')}")
    data = payload.get("data") or {}
    names = data.get("fields") or []
    return [dict(zip(names, item)) for item in data.get("items") or []]


def is_open_day(today: str) -> bool:
    rows = tushare_query(
        "trade_cal",
        {"exchange": "SSE", "start_date": today, "end_date": today},
        fields="cal_date,is_open",
    )
    for row in rows:
        if row.get("cal_date") == today:
            return str(row.get("is_open", "0")) == "1"
    return False


def classify(bias_pct: float) -> Tuple[str, bool]:
    if bias_pct >= 10.0:
        return "🔴 强减仓(≥+10% → 降至50%)", True
    if bias_pct >= 8.0:
        return "🟠 预警/分批减仓(+8%~+10%)", True
    if bias_pct > 0.0:
        return "🟢 正常持有(0%~+8%)", False
    return "🔴 回踩接回(≤0% → 恢复100%)", True


def compute_rsi(prices: List[float], period: int = RSI_PERIOD) -> Optional[float]:
    if len(prices) < period + 1:
        return None
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    alpha = 1.0 / period
    avg_gain = max(deltas[0], 0.0)
    avg_loss = max(-deltas[0], 0.0)
    for d in deltas[1:]:
        gain = d if d > 0.0 else 0.0
        loss = -d if d < 0.0 else 0.0
        avg_gain = alpha * gain + (1.0 - alpha) * avg_gain
        avg_loss = alpha * loss + (1.0 - alpha) * avg_loss
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def classify_rsi(rsi: Optional[float]) -> Tuple[str, bool]:
    if rsi is None:
        return "⚪ RSI不足", False
    if rsi <= RSI_BUY:
        return "🟢 RSI≤47 买入区间", True
    if rsi >= RSI_SELL:
        return "🔴 RSI≥63 止盈区间", True
    return "🟡 RSI中性(47~63)", False


def fetch_etf(code: str, name: str, end_date: str) -> Dict[str, Any]:
    start_date = (datetime.strptime(end_date, "%Y%m%d") - timedelta(days=260)).strftime("%Y%m%d")
    daily = tushare_query(
        "fund_daily",
        {"ts_code": code, "start_date": start_date, "end_date": end_date},
        fields="ts_code,trade_date,close,pct_chg",
    )
    adj = tushare_query(
        "fund_adj",
        {"ts_code": code, "start_date": start_date, "end_date": end_date},
        fields="ts_code,trade_date,adj_factor",
    )

    adj_by_date = {row.get("trade_date"): row.get("adj_factor") for row in adj}
    rows: List[Dict[str, Any]] = []
    for row in daily:
        trade_date = row.get("trade_date")
        factor = adj_by_date.get(trade_date)
        if not trade_date or factor in (None, ""):
            continue
        try:
            close = float(row["close"])
            factor_f = float(factor)
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(
            {
                "trade_date": trade_date,
                "close": close,
                "pct_chg": _to_float(row.get("pct_chg")),
                "adj_close": close * factor_f,
            }
        )

    rows.sort(key=lambda r: r["trade_date"])
    if len(rows) < 120:
        raise RuntimeError(f"{code} has only {len(rows)} usable rows (<120)")

    ma120 = sum(r["adj_close"] for r in rows[-120:]) / 120.0
    latest = rows[-1]
    bias_pct = (latest["adj_close"] / ma120 - 1.0) * 100.0
    signal, ma_alert = classify(bias_pct)
    rsi14 = compute_rsi([r["adj_close"] for r in rows], RSI_PERIOD)
    rsi_signal, rsi_alert = classify_rsi(rsi14)
    return {
        "code": code,
        "name": name,
        "date": latest["trade_date"],
        "close": latest["close"],
        "pct_chg": latest["pct_chg"],
        "adj_close": latest["adj_close"],
        "ma120": ma120,
        "bias_pct": bias_pct,
        "signal": signal,
        "ma_alert": ma_alert,
        "rsi14": rsi14,
        "rsi_signal": rsi_signal,
        "rsi_alert": rsi_alert,
        "alert": ma_alert or rsi_alert,
    }


def qoder_bin() -> str:
    return (
        os.environ.get("QODER_BIN")
        or shutil.which("qodercli")
        or "/Users/xiaoye/.qoder/bin/qodercli/qodercli-1.1.102"
    )


def hermes_bin() -> str:
    return (
        os.environ.get("HERMES_BIN")
        or shutil.which("hermes")
        or str(Path.home() / ".local/bin/hermes")
    )


def binary_exists(binary: str) -> bool:
    return bool(shutil.which(binary)) or Path(binary).is_file()


def strip_session_meta(text: str) -> str:
    lines = text.rstrip().splitlines()
    while lines:
        last = lines[-1].strip().lower()
        if last.startswith("session_id:") or last.startswith("session:"):
            lines.pop()
        else:
            break
    return "\n".join(lines).strip()


def build_prompt(metrics: List[Dict[str, Any]]) -> str:
    snapshot = [
        {
            "code": m["code"],
            "name": m["name"],
            "date": fmt_date(m["date"]),
            "close": round(m["close"], 4),
            "pct_chg": round(m["pct_chg"], 2),
            "adj_close": round(m["adj_close"], 4),
            "ma120": round(m["ma120"], 4),
            "bias_pct": round(m["bias_pct"], 2),
            "ma_signal": m["signal"],
            "rsi14": round(m["rsi14"], 2) if m["rsi14"] is not None else None,
            "rsi_signal": m["rsi_signal"],
        }
        for m in metrics
    ]
    return (
        "你是严谨的红利低波ETF逆向纪律观察员。下面是今日收盘的 MA120 乖离率与 RSI14 双指标监控数据（JSON）：\n"
        f"{json.dumps(snapshot, ensure_ascii=False, indent=2)}\n\n"
        "请写一段 120–180 字的中文收盘简评，结合 MA120 乖离率（+8%~+10% 减至50%、回踩 ≤0% 接回100%）"
        "与 RSI14（≤47 买入区间、≥63 止盈区间）给出克制客观的纪律观察。"
        "拒绝夸张和营销话术；不要标题、不要 Markdown、不要分点，只输出一个自然段。"
    )


def fallback_briefing(metrics: List[Dict[str, Any]]) -> str:
    primary = metrics[0]
    alerts = sum(1 for m in metrics if m["alert"])
    biases = [m["bias_pct"] for m in metrics]
    rsi_str = f"{primary['rsi14']:.1f}" if primary["rsi14"] is not None else "N/A"
    return (
        f"今日红利低波板块收盘，主观察 {primary['code']} {primary['name']} 的 MA120 乖离率为 "
        f"{primary['bias_pct']:+.2f}%（{primary['signal']}），RSI14 为 {rsi_str}（{primary['rsi_signal']}）。"
        f"四只ETF中 {alerts} 只触发纪律信号，乖离率区间 {min(biases):+.2f}% ~ {max(biases):+.2f}%。"
        "策略维持双信号纪律：MA120 +8%~+10% 减至50%、≤0% 接回100%；RSI14 ≤47 买、≥63 卖。"
    )


def ai_briefing(metrics: List[Dict[str, Any]]) -> str:
    prompt = build_prompt(metrics)

    binary = qoder_bin()
    if binary_exists(binary):
        try:
            proc = subprocess.run(
                [binary, "-p", prompt, "--output-format", "text"],
                capture_output=True,
                text=True,
                timeout=QODER_TIMEOUT,
            )
            text = (proc.stdout or "").strip()
            if proc.returncode == 0 and text:
                return text
            detail = ((proc.stderr or proc.stdout) or "").strip()[:300]
            print(f"[Warn] qodercli failed (rc={proc.returncode}): {detail}", file=sys.stderr)
        except subprocess.TimeoutExpired:
            print(f"[Warn] qodercli timed out after {QODER_TIMEOUT}s.", file=sys.stderr)
        except Exception as exc:
            print(f"[Warn] qodercli invocation failed: {exc}", file=sys.stderr)

    hbin = hermes_bin()
    if binary_exists(hbin):
        try:
            proc = subprocess.run(
                [hbin, "chat", "-Q", "-q", prompt],
                capture_output=True,
                text=True,
                timeout=QODER_TIMEOUT,
            )
            text = strip_session_meta(proc.stdout or "")
            if proc.returncode == 0 and text:
                return text
            detail = ((proc.stderr or proc.stdout) or "").strip()[:300]
            print(f"[Warn] hermes chat failed (rc={proc.returncode}): {detail}", file=sys.stderr)
        except subprocess.TimeoutExpired:
            print(f"[Warn] hermes chat timed out after {QODER_TIMEOUT}s.", file=sys.stderr)
        except Exception as exc:
            print(f"[Warn] hermes chat invocation failed: {exc}", file=sys.stderr)

    print("[Warn] no AI backend available; using deterministic briefing.", file=sys.stderr)
    return fallback_briefing(metrics)


def build_card(metrics: List[Dict[str, Any]], latest_date: str, briefing: str) -> Dict[str, Any]:
    any_alert = any(m["alert"] for m in metrics)
    title = (
        f"🚨 红利低波触发信号 | {fmt_date(latest_date)}"
        if any_alert
        else f"📊 红利低波收盘简报 | {fmt_date(latest_date)}"
    )
    lines = [
        f"**{m['name']}**（{m['code']}）收盘 {m['close']:.3f}（{m['pct_chg']:+.2f}%）"
        f"｜MA120乖离 {m['bias_pct']:+.2f}%（{m['signal']}）"
        f"｜RSI14 {m['rsi14']:.1f}（{m['rsi_signal']}）"
        if m["rsi14"] is not None
        else f"**{m['name']}**（{m['code']}）收盘 {m['close']:.3f}（{m['pct_chg']:+.2f}%）"
        f"｜MA120乖离 {m['bias_pct']:+.2f}%（{m['signal']}）｜{m['rsi_signal']}"
        for m in metrics
    ]
    elements = [
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
        {"tag": "hr"},
        {"tag": "div", "text": {"tag": "lark_md", "content": f"**🤖 AI 简报**\n{briefing}"}},
        {"tag": "div", "text": {"tag": "lark_md", "content": f"**规则提醒**：{RULE_REMINDER}"}},
    ]
    return {
        "msg_type": "interactive",
        "card": {
            "header": {
                "template": "red" if any_alert else "blue",
                "title": {"tag": "plain_text", "content": title},
            },
            "elements": elements,
        },
    }


def build_text_message(metrics: List[Dict[str, Any]], latest_date: str, briefing: str) -> str:
    any_alert = any(m["alert"] for m in metrics)
    header = (
        f"🚨 红利低波触发信号 | {fmt_date(latest_date)}"
        if any_alert
        else f"📊 红利低波收盘简报 | {fmt_date(latest_date)}"
    )
    lines = [
        f"{m['name']}({m['code']}) 收盘 {m['close']:.3f}({m['pct_chg']:+.2f}%)"
        f" | MA120乖离 {m['bias_pct']:+.2f}%({m['signal']})"
        + (f" | RSI14 {m['rsi14']:.1f}({m['rsi_signal']})" if m["rsi14"] is not None else f" | {m['rsi_signal']}")
        for m in metrics
    ]
    return "\n".join(
        [
            header,
            *lines,
            "",
            f"🤖 AI 简报：\n{briefing}",
            "",
            f"📌 规则提醒：{RULE_REMINDER}",
        ]
    )


def sign_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    secret = os.environ.get("FEISHU_SECRET", "").strip()
    if not secret:
        return payload
    timestamp = str(int(time.time()))
    string_to_sign = f"{timestamp}\n{secret}"
    sign = base64.b64encode(
        hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    ).decode("utf-8")
    signed = dict(payload)
    signed["timestamp"] = timestamp
    signed["sign"] = sign
    return signed


def send_to_feishu(payload: Dict[str, Any]) -> None:
    url = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    resp = requests.post(url, json=payload, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") == 0 or data.get("StatusCode") == 0:
        return
    raise RuntimeError(f"Feishu webhook rejected payload: {data}")


def send_to_hermes(target: str, text: str) -> None:
    hbin = hermes_bin()
    proc = subprocess.run(
        [hbin, "send", "--to", target, "--file", "-"],
        input=text,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        detail = ((proc.stderr or proc.stdout) or "").strip()
        raise RuntimeError(f"hermes send failed (rc={proc.returncode}): {detail}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="红利低波ETF MA120 乖离率日频监控")
    parser.add_argument("--dry-run", action="store_true", help="打印指标与消息预览，不发送")
    parser.add_argument("--force", action="store_true", help="忽略交易日检查，强制运行")
    parser.add_argument("--no-ai", action="store_true", help="跳过 AI 简报，使用确定性摘要")
    parser.add_argument("--to", default=None, help="Hermes delivery target, e.g. weixin; overrides HERMES_TARGET")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    load_env()

    hermes_target = (args.to or os.environ.get("HERMES_TARGET", "")).strip()
    feishu_url = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()

    if not os.environ.get("TUSHARE_TOKEN", "").strip():
        print("[Error] TUSHARE_TOKEN is not set (environment or .env).", file=sys.stderr)
        return 1
    if not args.dry_run and not hermes_target and not feishu_url:
        print(
            "[Error] Set HERMES_TARGET (or --to) or FEISHU_WEBHOOK_URL unless --dry-run.",
            file=sys.stderr,
        )
        return 1

    today = shanghai_now().strftime("%Y%m%d")
    if not args.force:
        try:
            open_today = is_open_day(today)
        except Exception as exc:
            print(f"[Error] trade_cal check failed: {exc}", file=sys.stderr)
            return 1
        if not open_today:
            print(f"[Skip] {today} is not an SSE trading day.")
            return 0

    metrics: List[Dict[str, Any]] = []
    for code, name in ETFS:
        try:
            metrics.append(fetch_etf(code, name, today))
        except Exception as exc:
            print(f"[Warn] {code} {name} skipped: {exc}", file=sys.stderr)
    if not metrics:
        print("[Error] No ETF data available.", file=sys.stderr)
        return 1

    latest_date = max(m["date"] for m in metrics)
    briefing = fallback_briefing(metrics) if args.no_ai else ai_briefing(metrics)

    if args.dry_run:
        for m in metrics:
            rsi_s = f"{m['rsi14']:.2f}" if m["rsi14"] is not None else "N/A"
            print(
                f"{m['code']} {m['name']} | {fmt_date(m['date'])} | close={m['close']:.3f} "
                f"pct_chg={m['pct_chg']:+.2f}% | adj_close={m['adj_close']:.4f} "
                f"ma120={m['ma120']:.4f} | bias={m['bias_pct']:+.2f}% ({m['signal']}) "
                f"| rsi14={rsi_s} ({m['rsi_signal']})"
            )
        print(f"\n🤖 AI 简报:\n{briefing}")
        if hermes_target or not feishu_url:
            print("\nHermes text message:")
            print(build_text_message(metrics, latest_date, briefing))
        if feishu_url:
            payload = sign_payload(build_card(metrics, latest_date, briefing))
            print("\nFeishu payload:")
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    try:
        if hermes_target:
            send_to_hermes(hermes_target, build_text_message(metrics, latest_date, briefing))
        else:
            send_to_feishu(sign_payload(build_card(metrics, latest_date, briefing)))
    except Exception as exc:
        print(f"[Error] notification failed: {exc}", file=sys.stderr)
        return 1

    alerts = sum(1 for m in metrics if m["alert"])
    channel = f"hermes:{hermes_target}" if hermes_target else "feishu"
    print(f"[OK] {fmt_date(latest_date)} sent {len(metrics)} ETFs via {channel}, alerts={alerts}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
