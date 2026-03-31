from __future__ import annotations

import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from contracts.security_finding import SecurityFinding, SecurityReport
from infrastructure.models import SecurityFinding as SecurityFindingModel
from orchestration.exceptions import SecurityGateException


class ShinGate:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def persist_findings(self, project_id: str, run_id: str, report: SecurityReport) -> None:
        for finding in report.findings:
            record = SecurityFindingModel(
                id=str(uuid.uuid4()),
                project_id=project_id,
                run_id=run_id,
                severity=finding.severity.value,
                category=finding.category,
                description=finding.description,
                affected_file=finding.affected_file,
                line_number=finding.line_number,
                remediation=finding.remediation,
                is_blocking=finding.is_blocking,
            )
            self.session.add(record)
        await self.session.commit()

    def enforce(self, report: SecurityReport) -> None:
        blockers = [f for f in report.findings if f.is_blocking]
        if blockers:
            raise SecurityGateException(blockers)
