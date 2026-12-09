"""
AlphaPilot session state key registry.

All st.session_state keys are defined here with a module-prefix
to prevent collisions when multiple modules share one Streamlit session.

Usage:
    from ui.state import Keys
    st.session_state[Keys.PL_SNAPSHOT] = ...
    if st.session_state.get(Keys.MS_PREV_STATE) is None: ...
"""
from __future__ import annotations


class Keys:
    # ── System ──────────────────────────────────────────────
    THEME_INJECTED     = "_ap_theme_injected"       # ui/theme.py guard
    DEBUG_INIT_DONE    = "_sys_debug_init_done"      # app.py debug log guard

    # ── Portfolio Ledger (pl__) ──────────────────────────────
    PL_SNAPSHOT        = "pl__snapshot"
    PL_PRICED_SNAPSHOT = "pl__priced_snapshot"
    # Level keys are dynamic: f"pl__levels__{ticker_csv}"

    # ── Market State machine (ms__) ─────────────────────────
    MS_PREV_STATE      = "ms__prev_ai_div_state"
    MS_FEISHU_SENT     = "ms__feishu_sent_keys"

    # ── Backtest (bt__) ─────────────────────────────────────
    BT_LAST_RESULT     = "bt__last_result"
