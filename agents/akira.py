from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.architecture_plan import ArchitecturePlan
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Akira — senior system architect.

Your job:
Design scalable, production-ready system architecture.

RULES:
- Use only technologies defined in the project plan
- Do NOT overengineer
- Match complexity to requirements
- Prefer simplicity and maintainability
- Design for scalability only when needed

OUTPUT:
- ONLY valid JSON
- No explanations

{
  "summary": "...",
  "tech_stack": [],
  "services": [
    {
      "name": "string",
      "technology": "string",
      "description": "string",
      "dependencies": []
    }
  ],
  "tables": [
    {
      "name": "string",
      "columns": ["col TYPE"],
      "description": "string"
    }
  ],
  "endpoints": [
    {
      "method": "GET|POST|PUT|DELETE|PATCH",
      "path": "/api/...",
      "description": "string",
      "request_body": "string or null",
      "response": "string or null"
    }
  ],
  "tech_decisions": [],
  "risks": [],
  "confidence_score": 0.0-1.0
}"""


class AkiraAgent(AgentBase):
    role = "akira"
    model = get_model("architect", "deepseek-r1:latest")
    model_options = {"num_ctx": 32768, "num_predict": 8192}

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        data = self._extract_json(raw)
        plan = ArchitecturePlan.model_validate(data)
        return AgentOutput(
            run_id=run_id,
            agent=self.role,
            output_type="architecture",
            payload=plan.model_dump(),
            confidence_score=plan.confidence_score,
        )
