from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from ui.components import badge, notice, section_header

from .adapters import AdvisorConfig, load_advisor_overview


_STATE_VARIANTS = {
    "ok": "success",
    "warning": "warn",
    "empty": "warn",
    "invalid": "danger",
    "unavailable": "danger",
    "unchecked": "info",
}

_STATE_LABELS = {
    "ok": "正常",
    "warning": "需关注",
    "empty": "无数据",
    "invalid": "异常",
    "unavailable": "不可用",
    "unchecked": "未连接",
}


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _switch_workspace(workspace: str) -> None:
    st.session_state["main_workspace"] = workspace


@st.cache_data(ttl=60, show_spinner=False)
def _load_overview():
    return load_advisor_overview(AdvisorConfig.from_env())


def render_today() -> None:
    overview = _load_overview()
    summary = overview.summary

    st.subheader("今日决策台")
    st.caption("只读汇总 · 不刷新外部数据 · 不调用模型 · 不生成交易指令")

    kpi_columns = st.columns(4)
    kpi_columns[0].metric("已估值市值", _money(float(summary.get("total_market_value") or 0)), summary.get("valuation_as_of") or "无估值日期")
    kpi_columns[1].metric("持仓覆盖", f"{summary.get('priced_position_count', 0)}/{summary.get('open_position_count', 0)}", f"{float(summary.get('valuation_coverage') or 0):.0%}")
    kpi_columns[2].metric("未实现盈亏", _money(float(summary.get("unrealized_pnl") or 0)))
    kpi_columns[3].metric("累计分红", _money(float(summary.get("dividends") or 0)))

    if summary.get("valuation_partial"):
        st.markdown(notice("当前组合仅完成部分估值；市值、权重和未实现盈亏不能视为完整账户结果。", "warn"), unsafe_allow_html=True)

    st.markdown(section_header("数据与服务状态", "每个来源独立降级，任一来源故障不会阻塞 TODAY", "SYSTEM"), unsafe_allow_html=True)
    status_columns = st.columns(len(overview.statuses))
    for column, status in zip(status_columns, overview.statuses):
        with column:
            st.markdown(badge(_STATE_LABELS.get(status.state, status.state), _STATE_VARIANTS.get(status.state, "default")), unsafe_allow_html=True)
            st.markdown(f"**{status.label}**")
            st.caption(status.headline)
            if status.detail:
                st.caption(status.detail)
            if status.as_of:
                st.caption(f"截至 {status.as_of}")

    st.markdown(section_header("持仓风险快照", "权重按已有本地估值计算；无价格持仓不会被隐藏", "PORTFOLIO"), unsafe_allow_html=True)
    if overview.positions:
        position_rows = [
            {
                "标的": item["ticker"],
                "市值": item["market_value"],
                "权重": item["weight"] * 100 if item["weight"] is not None else None,
                "未实现盈亏": item["pnl_pct"],
                "提示": " / ".join(item["flags"]) or "正常",
            }
            for item in overview.positions
        ]
        st.dataframe(
            pd.DataFrame(position_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "市值": st.column_config.NumberColumn(format="$%.2f"),
                "权重": st.column_config.NumberColumn(format="%.1f%%"),
                "未实现盈亏": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
    else:
        st.info("账本里还没有可展示的开放持仓。")

    evidence_left, evidence_right = st.columns(2)
    with evidence_left:
        st.markdown(section_header("美股策略证据", "最近本地回测记录，不自动重跑", "BACKTEST"), unsafe_allow_html=True)
        if overview.backtests:
            rows = [
                {
                    "策略": item.get("strategy_name"),
                    "总收益": float(item.get("total_return") or 0) * 100,
                    "最大回撤": float(item.get("max_drawdown") or 0) * 100,
                    "Sharpe": item.get("sharpe_ratio"),
                    "日期": str(item.get("created_at") or "")[:10],
                }
                for item in overview.backtests
            ]
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "总收益": st.column_config.NumberColumn(format="%.1f%%"),
                    "最大回撤": st.column_config.NumberColumn(format="%.1f%%"),
                    "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                },
            )
        else:
            st.info("暂无可引用的美股回测记录。")

    with evidence_right:
        st.markdown(section_header("A 股研究证据", "读取 qalab 已落盘元数据，不运行研究任务", "RESEARCH"), unsafe_allow_html=True)
        ashare = overview.ashare
        st.write(f"**数据快照：** {ashare.get('snapshot_status', 'unavailable')}")
        st.caption(ashare.get("snapshot_range") or "暂无快照范围")
        promoted = ashare.get("promoted_factors") or []
        st.write(f"**晋级因子：** {', '.join(promoted) if promoted else '无'}")
        st.write(f"**研究结论：** {ashare.get('research_status', 'unavailable')}")
        st.markdown(notice("当前没有已准入的 A 股策略，研究结果不会被展示为交易建议。", "info"), unsafe_allow_html=True)

    st.markdown(section_header("下一步检查清单", "规则确定、可追溯；只导航，不自动执行", "ADVISOR"), unsafe_allow_html=True)
    for index, action in enumerate(overview.actions):
        left, right = st.columns([5, 1])
        with left:
            variant = "warn" if action["level"] in {"high", "medium"} else "info"
            title = escape(action["title"])
            detail = escape(action["detail"])
            st.markdown(notice(f"<strong>{title}</strong><br>{detail}", variant), unsafe_allow_html=True)
        with right:
            if action["workspace"] != "TODAY":
                st.button(
                    "打开",
                    key=f"advisor_action_{index}",
                    width="stretch",
                    on_click=_switch_workspace,
                    args=(action["workspace"],),
                )

    st.markdown(section_header("功能入口", "保留 AlphaPilot 现有页面", "NAVIGATION"), unsafe_allow_html=True)
    shortcuts = st.columns(4)
    for column, (label, workspace) in zip(
        shortcuts,
        [("组合账本", "PORTFOLIO"), ("策略回测", "BACKTEST"), ("技术分析", "TECHNICAL"), ("红利低波", "DIVLOWVOL")],
    ):
        with column:
            st.button(label, key=f"advisor_shortcut_{workspace}", width="stretch", on_click=_switch_workspace, args=(workspace,))

    with st.expander("查看脱敏 AI 证据（尚未发送）"):
        st.json(overview.ai_payload)
        st.caption("不包含账户名、券商、数量、交易流水、备注、邮件、数据库路径或密钥。")
