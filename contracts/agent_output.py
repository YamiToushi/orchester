from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class AgentOutput(BaseModel):
    run_id: str
    agent: str
    output_type: str  # "architecture", "code", "schema", "config", "spec", "security", "qa", "debug", "decision"
    payload: dict[str, Any]
    confidence_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = []
    trace_id: str = ""

    @property
    def requires_kurai_review(self) -> bool:
        return self.confidence_score < 0.65
