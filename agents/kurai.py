from __future__ import annotations

import json
from sqlalchemy.ext.asyncio import AsyncSession
from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.kurai_decision import KuraiDecision
from infrastructure.claude_client import ClaudeClient
from infrastructure.repositories.agent_run_repo import AgentRunRepository
import time
import uuid

SYSTEM_PROMPT = """You are Kurai — CTO.

RULES:
- Final authority on architecture
- Evaluate architecture only
- Prevent overengineering
- Ensure simplicity + scalability balance
- Approve if sound. Reject only for fundamental flaws. Conditional for specific required changes.

STATE MANAGEMENT (Flutter projects):
- SIMPLE (single screen, no API, no auth) → setState
- MEDIUM (multi-screen, shared state, API) → Cubit
- COMPLEX (real-time, parallel state streams) → BLoC
- Over-engineering is a design FAILURE. Never BLoC for a calculator.
- Non-Flutter projects → state_management: "N/A"

FOLDER NAME:
- snake_case, max 20 chars, descriptive
- e.g. calc, todo, chat_app, todo_api, bit_masks, tz_search, weather
- Never: app, project, myapp

OUTPUT:
ONLY JSON:
{
  "decision": "approved|rejected|conditional",
  "rationale": "clear explanation",
  "conditions": ["required changes if conditional, empty otherwise"],
  "architecture_notes": ["optional notes"],
  "confidence_score": 0.0-1.0,
  "implementation_strategy": {
    "folder_name": "max 20 chars snake_case",
    "state_management": "setState|Cubit|BLoC|N/A",
    "state_management_reason": "one sentence",
    "recommended_packages": ["package: ^version — purpose"],
    "folder_structure": ["lib/main.dart", "lib/screens/...", "lib/services/..."],
    "key_decisions": ["decision — reason"]
  }
}"""


class KuraiAgent:
    role = "kurai"
    model = "claude-via-sdk"

    def __init__(self, session: AsyncSession):
        self.session = session
        self.claude = ClaudeClient()
        self.run_repo = AgentRunRepository(session)

    async def execute(self, input: AgentInput) -> AgentOutput:
        task_id = input.task_id or str(uuid.uuid4())
        run = await self.run_repo.create(task_id, input.project_id, self.role, self.model, input)
        start = time.monotonic()
        try:
            architecture_json = json.dumps(input.context.get("architecture_plan", {}), indent=2)
            decision = await self.claude.get_kurai_decision(SYSTEM_PROMPT, architecture_json)
            duration_ms = int((time.monotonic() - start) * 1000)
            output = AgentOutput(
                run_id=run.id,
                agent=self.role,
                output_type="decision",
                payload=decision.model_dump(),
                confidence_score=decision.confidence_score,
            )
            await self.run_repo.complete(run.id, output, duration_ms)
            return output
        except Exception as e:
            await self.run_repo.fail(run.id, str(e))
            raise
