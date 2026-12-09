"""Three-state results. Missing data is UNKNOWN, never a silent pass."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"   # data missing or score uncertain near a cutoff


@dataclass
class GateResult:
    name: str
    status: Status
    reason: str = ""
    details: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == Status.PASS


def combine(results: list[GateResult]) -> Status:
    """Any FAIL -> FAIL. Otherwise any UNKNOWN -> UNKNOWN. Otherwise PASS."""
    if any(r.status == Status.FAIL for r in results):
        return Status.FAIL
    if any(r.status == Status.UNKNOWN for r in results):
        return Status.UNKNOWN
    return Status.PASS
