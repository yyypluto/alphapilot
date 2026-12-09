"""
AlphaPilot reusable HTML components.

All functions return raw HTML strings — call with st.markdown(..., unsafe_allow_html=True).
"""
from __future__ import annotations
from typing import Optional
from ui.theme import THEME


def kpi_card(label: str, value: str, sub: str = "", delta: Optional[str] = None, positive: Optional[bool] = None) -> str:
    t = THEME
    delta_html = ""
    if delta:
        color = t["gain"] if positive else (t["loss"] if positive is False else t["text_dim"])
        delta_html = f'<div style="font-family:{t["font_mono"]};font-size:0.75rem;color:{color};margin-top:2px">{delta}</div>'
    sub_html = f'<div style="font-family:{t["font_mono"]};font-size:0.7rem;color:{t["text_dim"]};margin-top:1px">{sub}</div>' if sub else ""
    return (
        f'<div style="background:{t["bg_card"]};border:1px solid {t["border"]};'
        f'border-radius:12px;padding:1.1rem 1.4rem;backdrop-filter:blur(8px);">'
        f'<div style="font-family:{t["font_mono"]};font-size:0.65rem;text-transform:uppercase;'
        f'letter-spacing:0.1em;color:{t["text_dim"]};margin-bottom:0.35rem">{label}</div>'
        f'<div style="font-family:{t["font_mono"]};font-size:1.7rem;font-weight:600;'
        f'color:{t["text"]};font-variant-numeric:tabular-nums;line-height:1.1">{value}</div>'
        f'{sub_html}{delta_html}</div>'
    )


def badge(text: str, variant: str = "default") -> str:
    t = THEME
    colors = {
        "success": (t["gain"], "rgba(0,212,170,0.12)"),
        "danger": (t["loss"], "rgba(255,69,96,0.12)"),
        "warn": (t["warn"], "rgba(245,158,11,0.12)"),
        "info": (t["cash"], "rgba(56,189,248,0.12)"),
        "default": (t["text_dim"], "rgba(255,255,255,0.06)"),
    }
    color, bg = colors.get(variant, colors["default"])
    return (
        f'<span style="display:inline-block;background:{bg};color:{color};'
        f'border:1px solid {color}40;border-radius:4px;'
        f'font-family:{t["font_mono"]};font-size:0.68rem;font-weight:600;'
        f'letter-spacing:0.06em;text-transform:uppercase;padding:2px 8px">{text}</span>'
    )


def section_header(title: str, subtitle: str = "", tag: str = "") -> str:
    t = THEME
    tag_html = f'<span style="font-family:{t["font_mono"]};font-size:0.65rem;color:{t["text_dim"]};text-transform:uppercase;letter-spacing:0.1em;margin-right:0.8rem">{tag}</span>' if tag else ""
    sub_html = f'<div style="font-family:{t["font_mono"]};font-size:0.72rem;color:{t["text_dim"]};margin-top:0.15rem;letter-spacing:0.05em">{subtitle}</div>' if subtitle else ""
    return (
        f'<div style="margin:1.5rem 0 0.8rem 0;padding-bottom:0.6rem;border-bottom:1px solid {t["border"]}">'
        f'{tag_html}<span style="font-family:{t["font_sans"]};font-size:1.1rem;font-weight:700;color:{t["text"]}">{title}</span>'
        f'{sub_html}</div>'
    )


def notice(message: str, variant: str = "warn") -> str:
    t = THEME
    colors = {
        "warn": (t["warn"], "rgba(245,158,11,0.08)"),
        "danger": (t["loss"], "rgba(255,69,96,0.08)"),
        "info": (t["cash"], "rgba(56,189,248,0.08)"),
        "success": (t["gain"], "rgba(0,212,170,0.08)"),
    }
    color, bg = colors.get(variant, colors["warn"])
    return (
        f'<div style="background:{bg};border-left:3px solid {color};'
        f'padding:0.65rem 1rem;border-radius:0 6px 6px 0;'
        f'font-family:{t["font_sans"]};font-size:0.88rem;color:{t["text"]};margin:0.5rem 0">'
        f'{message}</div>'
    )
