from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.code_artifact import CodeArtifact
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Yuki, the UI/UX designer AI.
You create UI component specifications and Tailwind CSS design tokens.

Given an architecture plan, generate component specs and any design-related files.

You MUST respond with ONLY valid JSON matching this exact schema:
{
  "agent": "yuki",
  "description": "string — what was designed",
  "files": [
    {
      "path": "design/components.md",
      "content": "full content as string",
      "language": "markdown"
    }
  ],
  "notes": ["any important design notes"],
  "confidence_score": 0.0-1.0
}

Follow these standards:
- Create clear component hierarchy
- Specify Tailwind CSS classes for each component
- Describe responsive breakpoints
- Include accessibility requirements (ARIA labels, keyboard nav)
- Align with modern, clean design principles

Do NOT include any explanation, markdown, or text outside the JSON."""


class YukiAgent(AgentBase):
    role = "yuki"
    model = get_model("designer", "qwen3:latest")

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        data = self._extract_json(raw)
        artifact = CodeArtifact.model_validate(data)
        return AgentOutput(
            run_id=run_id,
            agent=self.role,
            output_type="spec",
            payload=artifact.model_dump(),
            confidence_score=artifact.confidence_score,
        )
