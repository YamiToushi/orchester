from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, field_validator


class Decision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    CONDITIONAL = "conditional"


class ImplementationStrategy(BaseModel):
    folder_name: str = ""                       # short snake_case, max 20 chars, e.g. "calc", "bit_masks"
    state_management: str = "setState"          # "setState" | "Cubit" | "Provider" | "BLoC"
    state_management_reason: str = ""
    recommended_packages: list[str] = []        # e.g. ["flutter_bloc: ^8.1.6", "http: ^1.2.0"]
    folder_structure: list[str] = []            # key dirs/files, e.g. ["lib/screens/", "lib/services/"]
    key_decisions: list[str] = []               # e.g. ["Use REST via http package", "SQLite for local storage"]

    @field_validator("recommended_packages", "folder_structure", "key_decisions", mode="before")
    @classmethod
    def coerce_list(cls, v):
        if isinstance(v, str):
            return [v] if v else []
        return v or []


class KuraiDecision(BaseModel):
    decision: Decision
    rationale: str
    conditions: list[str] = []      # required changes if "conditional"
    architecture_notes: list[str] = []
    confidence_score: float = 0.9
    implementation_strategy: ImplementationStrategy = ImplementationStrategy()
