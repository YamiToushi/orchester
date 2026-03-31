from __future__ import annotations

import uuid
from datetime import datetime
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from infrastructure.models import AgentRun, AgentInput as AgentInputModel, AgentOutput as AgentOutputModel
from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput


class AgentRunRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, task_id: str, project_id: str, agent_name: str, model_used: str, input: AgentInput) -> AgentRun:
        run_id = str(uuid.uuid4())
        run = AgentRun(
            id=run_id,
            task_id=task_id,
            project_id=project_id,
            agent_name=agent_name,
            model_used=model_used,
        )
        self.session.add(run)

        agent_input = AgentInputModel(
            id=str(uuid.uuid4()),
            run_id=run_id,
            payload=input.model_dump(),
        )
        self.session.add(agent_input)
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def complete(self, run_id: str, output: AgentOutput, duration_ms: int) -> None:
        run = await self._get(run_id)
        if run:
            run.status = "completed"
            run.confidence_score = output.confidence_score
            run.duration_ms = duration_ms
            run.completed_at = datetime.utcnow()

            agent_output = AgentOutputModel(
                id=str(uuid.uuid4()),
                run_id=run_id,
                output_type=output.output_type,
                payload=output.payload,
                confidence_score=output.confidence_score,
            )
            self.session.add(agent_output)
            await self.session.commit()

    async def fail(self, run_id: str, error: str) -> None:
        run = await self._get(run_id)
        if run:
            run.status = "failed"
            run.error_message = error
            run.completed_at = datetime.utcnow()
            await self.session.commit()

    async def _get(self, run_id: str) -> AgentRun | None:
        result = await self.session.execute(select(AgentRun).where(AgentRun.id == run_id))
        return result.scalar_one_or_none()

    async def list_by_project(self, project_id: str) -> list[AgentRun]:
        result = await self.session.execute(
            select(AgentRun).where(AgentRun.project_id == project_id).order_by(AgentRun.started_at)
        )
        return list(result.scalars().all())
