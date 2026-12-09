"""
Market state machine — Attack / Defense / Escape.

Extracted from app.py to keep the Streamlit UI layer thin.
State IDs: 0 = Attack, 1 = Defense, 2 = Escape
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd


STATE_CONFIGS: Dict[int, Dict[str, str]] = {
    0: {
        "name": "⚔️ State 0: 进攻模式 (Attack Mode)",
        "signal": "SOXX/QQQ Ratio 趋势向上 或 Divergence 为绿色",
        "position": "100% QLD（或 50% QLD + 50% QQQ）",
        "logic": "硬件基建疯狂，应用端跟进，牛市主升浪。<strong>这时候要贪婪。</strong>",
        "color": "#16a34a",
        "bg": "#f0fdf4",
    },
    1: {
        "name": "🛡️ State 1: 防御模式 (Defense Mode)",
        "signal": "Divergence 亮起 🟠 橙色预警（QQQ 新高，但 SOXX 滞涨）",
        "position": "卖出所有 QLD，换成 QQQ（1倍杠杆）",
        "logic": "动能减弱，再拿 2倍杠杆风险收益比（Sharpe Ratio）变差。降回 1倍，既不踏空，又规避了杠杆损耗。",
        "color": "#ea580c",
        "bg": "#fff7ed",
    },
    2: {
        "name": "🚨 State 2: 撤退模式 (Escape Mode)",
        "signal": "Divergence 亮起 🔴 红色警报（严重背离）或 TLT 与 QQQ 正相关且 TLT 暴跌",
        "position": "卖出 QQQ，换成 SGOV / 现金",
        "logic": "市场即将反转，<strong>保住胜利果实。</strong>",
        "color": "#dc2626",
        "bg": "#fef2f2",
    },
}


def get_state_config(state_id: int) -> Dict[str, str]:
    """Return config dict for a given state ID (0/1/2)."""
    return STATE_CONFIGS.get(state_id, STATE_CONFIGS[0])


def get_all_state_configs() -> Dict[int, Dict[str, str]]:
    """Return the full state config mapping."""
    return STATE_CONFIGS


def calculate_market_state(
    stock_data: Dict[str, Any],
    pivot_close: Optional[pd.DataFrame],
) -> int:
    """
    Determine the current market state.

    Returns:
        0 = Attack (进攻)
        1 = Defense (防御)
        2 = Escape (撤退)
    """
    try:
        from utils import calculate_divergence_metrics  # avoid circular at module level

        qqq_df = stock_data.get("QQQ")
        soxx_df = stock_data.get("SOXX")

        if qqq_df is None or soxx_df is None or qqq_df.empty or soxx_df.empty:
            return 0  # default: attack

        div_df = calculate_divergence_metrics(qqq_df, soxx_df, window=60)
        if div_df is None or div_df.empty:
            return 0

        latest = div_df.iloc[-1]
        signal = latest.get("Divergence_Signal", "🟢 趋势健康")

        # Check bonds-crash risk: TLT/QQQ positive corr + TLT sharp drawdown
        bonds_crash_risk = False
        if (
            pivot_close is not None
            and "TLT" in pivot_close.columns
            and "QQQ" in pivot_close.columns
        ):
            df_corr = pivot_close[["TLT", "QQQ"]].dropna().tail(60)
            if len(df_corr) >= 20:
                corr_tlt_qqq = df_corr["TLT"].pct_change().corr(
                    df_corr["QQQ"].pct_change()
                )
                tlt_dd_20 = (
                    df_corr["TLT"].iloc[-1]
                    / df_corr["TLT"].rolling(20, min_periods=5).max().iloc[-1]
                    - 1
                )
                if pd.notna(corr_tlt_qqq) and pd.notna(tlt_dd_20):
                    bonds_crash_risk = (corr_tlt_qqq > 0) and (tlt_dd_20 < -0.05)

        if ("🔴" in str(signal)) or bonds_crash_risk:
            return 2
        if "🟠" in str(signal):
            return 1
        return 0

    except Exception:
        return 0  # safe default
