from __future__ import annotations

import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.architecture_plan import ArchitecturePlan
from contracts.kurai_decision import KuraiDecision, Decision
from agents.kurai import KuraiAgent
from infrastructure.models import KuraiDecision as KuraiDecisionModel
from orchestration.exceptions import PipelineAbortedException
from infrastructure.database import AsyncSessionFactory


class KuraiGate:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.kurai = KuraiAgent(session)

    async def evaluate(self, project_id: str, plan: ArchitecturePlan) -> KuraiDecision:
        input = AgentInput(
            project_id=project_id,
            task_id=str(uuid.uuid4()),
            target_agent="kurai",
            instruction="Review this architecture plan and decide: approved, rejected, or conditional.",
            context={"architecture_plan": plan.model_dump()},
        )
        output: AgentOutput = await self.kurai.execute(input)
        decision = KuraiDecision.model_validate(output.payload)

        # Persist the decision
        record = KuraiDecisionModel(
            id=str(uuid.uuid4()),
            project_id=project_id,
            run_id=output.run_id,
            decision=decision.decision.value,
            rationale=decision.rationale,
            conditions={"items": decision.conditions} if decision.conditions else None,
        )
        self.session.add(record)
        await self.session.commit()

        return decision

    def enforce(self, decision: KuraiDecision) -> None:
        if decision.decision == Decision.REJECTED:
            raise PipelineAbortedException(decision.rationale)
