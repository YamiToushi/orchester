from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, computed_field


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class SecurityFinding(BaseModel):
    category: str        # e.g. "SQL Injection", "XSS", "Hardcoded Secret"
    severity: Severity
    description: str
    affected_file: str | None = None
    line_number: int | None = None
    remediation: str | None = None

    @computed_field
    @property
    def is_blocking(self) -> bool:
        return self.severity in (Severity.CRITICAL, Severity.HIGH)


class SecurityReport(BaseModel):
    findings: list[SecurityFinding]
    confidence_score: float = 0.8

    @computed_field
    @property
    def has_blockers(self) -> bool:
        return any(f.is_blocking for f in self.findings)
