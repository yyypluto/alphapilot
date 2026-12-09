"""
AlphaPilot design system — light editorial theme.

Single source of truth for colors, fonts, and component CSS.

Usage:
    from ui.theme import inject_theme, THEME
    inject_theme()   # call once in app entry point (idempotent via session_state)
"""
from __future__ import annotations

import streamlit as st

THEME = {
    # ── Surfaces ────────────────────────────────────────────
    "bg":            "#ffffff",
    "bg_card":       "#ffffff",
    "bg_card_hover": "#f8fafc",
    "bg_sidebar":    "#f8fafc",

    # ── Text ────────────────────────────────────────────────
    "text":       "#1f2937",
    "text_dim":   "#64748b",
    "text_ghost": "#94a3b8",

    # ── Semantic ────────────────────────────────────────────
    "accent": "#ea580c",   # brand orange
    "gain":   "#059669",
    "loss":   "#e11d48",
    "warn":   "#f59e0b",
    "cash":   "#3b82f6",

    # ── Lines ───────────────────────────────────────────────
    "border":        "#f1f5f9",
    "border_accent": "rgba(234,88,12,0.35)",

    # ── Type ────────────────────────────────────────────────
    "font_mono": "'Source Code Pro', 'SFMono-Regular', monospace",
    "font_sans": "'Lato', 'Helvetica Neue', sans-serif",
}

_CSS_INJECTED_KEY = "_ap_theme_injected"


def inject_theme() -> None:
    """Inject the design system CSS. Idempotent per session."""
    if st.session_state.get(_CSS_INJECTED_KEY):
        return

    t = THEME
    css = f"""
<style>
/* ===================================================================
   AlphaPilot Design System — Light Editorial
   =================================================================== */

@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;1,600&family=Lato:wght@400;700;900&family=Source+Code+Pro:wght@400;600&display=swap');

:root {{
  --ap-bg: {t["bg"]};
  --ap-bg-card: {t["bg_card"]};
  --ap-bg-card-hover: {t["bg_card_hover"]};
  --ap-bg-sidebar: {t["bg_sidebar"]};
  --ap-text: {t["text"]};
  --ap-text-dim: {t["text_dim"]};
  --ap-text-ghost: {t["text_ghost"]};
  --ap-accent: {t["accent"]};
  --ap-gain: {t["gain"]};
  --ap-loss: {t["loss"]};
  --ap-warn: {t["warn"]};
  --ap-cash: {t["cash"]};
  --ap-border: {t["border"]};
  --ap-border-accent: {t["border_accent"]};
  --ap-font-mono: {t["font_mono"]};
  --ap-font-sans: {t["font_sans"]};
  --ap-font-display: 'Playfair Display', Georgia, serif;
  --ap-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
  --ap-shadow-hover: 0 10px 20px -6px rgba(15,23,42,0.12);
  --ap-radius: 12px;
  --ap-radius-sm: 6px;
}}

/* ── Global ── */
.stApp {{
  background-color: var(--ap-bg);
  color: var(--ap-text);
}}
html, body, [class*="css"] {{
  font-family: var(--ap-font-sans);
  color: var(--ap-text);
}}
h1, h2, h3 {{
  font-family: var(--ap-font-display);
  color: var(--ap-text);
  font-weight: 700;
}}
h1 {{ font-size: 2.2rem; }}
h2 {{
  font-size: 1.5rem;
  border-bottom: 1px solid var(--ap-border);
  padding-bottom: 0.5rem;
}}

/* ── Header ── */
.ap-header {{
  text-align: center;
  padding: 2rem 0 1.5rem 0;
}}
.ap-header-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: rgba(234,88,12,0.08);
  border: 1px solid var(--ap-border-accent);
  color: var(--ap-accent);
  font-family: var(--ap-font-mono);
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.15em;
  padding: 4px 12px;
  border-radius: 20px;
  margin-bottom: 0.75rem;
}}
.ap-header-badge::before {{
  content: "";
  width: 6px;
  height: 6px;
  background: var(--ap-accent);
  border-radius: 50%;
  animation: pulse-glow 2s infinite;
}}
.ap-header-title {{
  font-family: var(--ap-font-display);
  font-size: 3rem;
  font-weight: 700;
  color: var(--ap-text);
  letter-spacing: -0.02em;
  line-height: 1;
  margin-bottom: 0.4rem;
}}
.ap-header-sub {{
  font-family: var(--ap-font-mono);
  font-size: 0.75rem;
  color: var(--ap-text-dim);
  letter-spacing: 0.12em;
  text-transform: uppercase;
}}
.ap-header-rule {{
  width: 40px;
  height: 2px;
  background: var(--ap-accent);
  margin: 1rem auto 0;
}}

/* ── Metric Cards ── */
div[data-testid="stMetric"] {{
  background: var(--ap-bg-card);
  border: 1px solid var(--ap-border);
  border-radius: var(--ap-radius);
  padding: 1.25rem 1.5rem;
  box-shadow: var(--ap-shadow);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
div[data-testid="stMetric"]:hover {{
  transform: translateY(-2px);
  box-shadow: var(--ap-shadow-hover);
}}
div[data-testid="stMetric"] label {{
  color: var(--ap-text-dim);
  font-family: var(--ap-font-mono);
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.1em;
}}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
  font-family: var(--ap-font-mono);
  font-size: 1.8rem;
  color: var(--ap-text);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
  background: transparent;
  border-bottom: 2px solid var(--ap-border);
  gap: 0;
  padding: 0;
}}
.stTabs [data-baseweb="tab"] {{
  background: transparent;
  color: var(--ap-text-dim);
  font-family: var(--ap-font-mono);
  font-weight: 600;
  font-size: 0.78rem;
  letter-spacing: 0.06em;
  padding: 0.7rem 1.4rem;
  border: none;
  border-bottom: 2px solid transparent;
  margin-bottom: -2px;
  transition: color 0.2s, border-color 0.2s;
}}
.stTabs [data-baseweb="tab"]:hover {{
  color: var(--ap-text);
}}
.stTabs [aria-selected="true"] {{
  color: var(--ap-accent);
  border-bottom: 2px solid var(--ap-accent);
}}

/* ── DataFrames ── */
.stDataFrame {{
  border-radius: var(--ap-radius);
  border: 1px solid var(--ap-border);
  overflow: hidden;
  box-shadow: var(--ap-shadow);
}}

/* ── Buttons ── */
.stButton > button {{
  background: transparent;
  color: var(--ap-accent);
  border: 1px solid var(--ap-border-accent);
  border-radius: 6px;
  font-family: var(--ap-font-mono);
  font-size: 0.8rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 0.4rem 1.2rem;
  transition: all 0.2s;
}}
.stButton > button:hover {{
  background: rgba(234,88,12,0.07);
  box-shadow: 0 0 0 3px rgba(234,88,12,0.12);
  transform: translateY(-1px);
}}
.stButton > button[kind="primary"] {{
  background: var(--ap-accent);
  color: #ffffff;
  border-color: var(--ap-accent);
}}
.stButton > button[kind="primary"]:hover {{
  background: #c2410c;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
  background-color: var(--ap-bg-sidebar);
  border-right: 1px solid var(--ap-border);
}}

/* ── Select / Input ── */
.stSelectbox > div > div,
.stTextInput > div > div,
.stNumberInput > div > div {{
  border: 1px solid var(--ap-border);
  border-radius: var(--ap-radius-sm);
  background: var(--ap-bg);
}}

/* ── Expanders ── */
.streamlit-expanderHeader {{
  background-color: var(--ap-bg-card);
  border: 1px solid var(--ap-border);
  border-radius: var(--ap-radius-sm);
  font-family: var(--ap-font-mono);
  font-size: 0.84rem;
  color: var(--ap-text);
}}
.streamlit-expanderContent {{
  background-color: var(--ap-bg-card);
  border: 1px solid var(--ap-border);
  border-top: none;
  border-radius: 0 0 var(--ap-radius-sm) var(--ap-radius-sm);
}}

/* ── Plotly ── */
.stPlotlyChart {{
  background: var(--ap-bg-card);
  border-radius: var(--ap-radius);
  border: 1px solid var(--ap-border);
  padding: 0.5rem;
  box-shadow: var(--ap-shadow);
}}

/* ── Misc ── */
hr {{ border-color: var(--ap-border); }}
#MainMenu, footer {{ visibility: hidden; }}
.stCaption {{ color: var(--ap-text-dim); font-family: var(--ap-font-mono); font-size: 0.75rem; }}
code {{ background: #f1f5f9; color: var(--ap-accent); border-radius: 4px; padding: 2px 6px; font-family: var(--ap-font-mono); }}

/* ── Animations ── */
@keyframes pulse-glow {{
  0%, 100% {{ opacity: 1; box-shadow: 0 0 0 0 rgba(234,88,12,0.5); }}
  50% {{ opacity: 0.8; box-shadow: 0 0 0 4px rgba(234,88,12,0); }}
}}

/* ── Portfolio Ledger: .pl-* ── */
.pl-scope {{
  color: var(--ap-text);
  font-family: var(--ap-font-sans);
}}
.pl-eyebrow {{
  font-family: var(--ap-font-mono);
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: var(--ap-accent);
  margin-bottom: 0.2rem;
}}
.pl-kpi-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  margin: 0.75rem 0;
}}
.pl-kpi {{
  background: var(--ap-bg-card);
  border: 1px solid var(--ap-border);
  border-radius: var(--ap-radius);
  padding: 1rem 1.25rem;
  min-width: 160px;
  flex: 1;
  box-shadow: var(--ap-shadow);
  transition: border-color 0.2s, transform 0.2s;
}}
.pl-kpi:hover {{
  border-color: var(--ap-border-accent);
  transform: translateY(-1px);
}}
.pl-kpi-label {{
  font-family: var(--ap-font-mono);
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ap-text-dim);
  margin-bottom: 0.35rem;
}}
.pl-kpi-value {{
  font-family: var(--ap-font-mono);
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--ap-text);
  font-variant-numeric: tabular-nums;
  line-height: 1.1;
}}
.pl-kpi-pos {{ color: var(--ap-gain) !important; }}
.pl-kpi-sub {{
  font-family: var(--ap-font-mono);
  font-size: 0.72rem;
  color: var(--ap-text-dim);
  margin-top: 0.2rem;
}}
.pl-notice {{
  background: #fffbeb;
  border: 1px solid rgba(245,158,11,0.35);
  border-left: 3px solid var(--ap-warn);
  border-radius: var(--ap-radius-sm);
  padding: 0.6rem 0.9rem;
  font-size: 0.82rem;
  color: var(--ap-text);
  margin: 0.5rem 0;
}}
.pl-notice-good {{
  background: #f0fdf4;
  border: 1px solid rgba(5,150,105,0.25);
  border-left: 3px solid var(--ap-gain);
  border-radius: var(--ap-radius-sm);
  padding: 0.6rem 0.9rem;
  font-size: 0.82rem;
  color: var(--ap-text);
  margin: 0.5rem 0;
}}
.pl-notice-info {{
  background: #eff6ff;
  border: 1px solid rgba(59,130,246,0.25);
  border-left: 3px solid var(--ap-cash);
  border-radius: var(--ap-radius-sm);
  padding: 0.6rem 0.9rem;
  font-size: 0.82rem;
  color: var(--ap-text);
  margin: 0.5rem 0;
}}
.pl-rule {{
  border: none;
  border-top: 1px solid var(--ap-border);
  margin: 1rem 0;
}}
.pl-section-title {{
  font-family: var(--ap-font-display);
  font-size: 1rem;
  font-weight: 700;
  color: var(--ap-text);
  margin-bottom: 0.1rem;
}}
.pl-section-meta {{
  font-family: var(--ap-font-mono);
  font-size: 0.7rem;
  color: var(--ap-text-dim);
  letter-spacing: 0.05em;
}}
.pl-stat-list {{
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  font-family: var(--ap-font-mono);
  font-size: 0.8rem;
  color: var(--ap-text-dim);
}}
.pl-stat-list strong {{
  color: var(--ap-text);
  font-weight: 600;
}}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)
    st.session_state[_CSS_INJECTED_KEY] = True
