from __future__ import annotations
from contracts.security_finding import SecurityFinding


class PipelineAbortedException(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Pipeline aborted: {reason}")


class SecurityGateException(Exception):
    def __init__(self, findings: list[SecurityFinding]):
        self.findings = findings
        blockers = [f for f in findings if f.is_blocking]
        super().__init__(f"Security gate blocked: {len(blockers)} critical/high finding(s)")
