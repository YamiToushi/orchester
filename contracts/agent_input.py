from __future__ import annotations
import uuid
from typing import Any
from pydantic import BaseModel, Field


class AgentOutputReference(BaseModel):
    run_id: str
    source_agent: str
    output_type: str
    payload: dict[str, Any]


class AgentInput(BaseModel):
    project_id: str
    task_id: str
    target_agent: str
    instruction: str
    context: dict[str, Any] = {}
    prior_outputs: list[AgentOutputReference] = []
    iteration_number: int = 0
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
