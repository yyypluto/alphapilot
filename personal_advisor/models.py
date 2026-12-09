from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceStatus:
    key: str
    label: str
    state: str
    headline: str
    detail: str = ""
    as_of: str = ""


@dataclass
class AdvisorOverview:
    summary: dict[str, Any] = field(default_factory=dict)
    positions: list[dict[str, Any]] = field(default_factory=list)
    statuses: list[SourceStatus] = field(default_factory=list)
    backtests: list[dict[str, Any]] = field(default_factory=list)
    ashare: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, str]] = field(default_factory=list)
    ai_payload: dict[str, Any] = field(default_factory=dict)
