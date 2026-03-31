from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid

from pydantic import BaseModel, Field


class MessageType(str, Enum):
    TASK = "task"
    REVIEW = "review"
    RESULT = "result"
    ERROR = "error"
    DECISION = "decision"


class AgentMessage(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    from_agent: str
    to_agent: str
    type: MessageType
    context: dict[str, Any] = {}
    input: dict[str, Any] = {}
    output: dict[str, Any] = {}
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    @classmethod
    def task(
        cls,
        from_agent: str,
        to_agent: str,
        input: dict[str, Any],
        context: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> AgentMessage:
        return cls(
            from_agent=from_agent,
            to_agent=to_agent,
            type=MessageType.TASK,
            input=input,
            context=context or {},
            trace_id=trace_id or str(uuid.uuid4()),
        )

    @classmethod
    def result(
        cls,
        from_agent: str,
        to_agent: str,
        output: dict[str, Any],
        confidence: float,
        trace_id: str,
    ) -> AgentMessage:
        return cls(
            from_agent=from_agent,
            to_agent=to_agent,
            type=MessageType.RESULT,
            output=output,
            confidence=confidence,
            trace_id=trace_id,
        )

    @classmethod
    def error(
        cls,
        from_agent: str,
        to_agent: str,
        error: str,
        trace_id: str,
    ) -> AgentMessage:
        return cls(
            from_agent=from_agent,
            to_agent=to_agent,
            type=MessageType.ERROR,
            output={"error": error},
            trace_id=trace_id,
        )
