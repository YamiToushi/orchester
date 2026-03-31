from __future__ import annotations
from pydantic import BaseModel, field_validator


class ServiceDefinition(BaseModel):
    name: str
    technology: str
    description: str
    dependencies: list[str] = []


class DatabaseTable(BaseModel):
    name: str
    columns: list[str]
    description: str


class ApiEndpoint(BaseModel):
    method: str
    path: str
    description: str
    request_body: str | None = None
    response: str | None = None


class ArchitecturePlan(BaseModel):
    summary: str
    tech_stack: list[str] = []
    services: list[ServiceDefinition]
    tables: list[DatabaseTable]
    endpoints: list[ApiEndpoint]
    tech_decisions: list[str] = []
    risks: list[str] = []
    confidence_score: float = 0.8

    @field_validator("tech_decisions", "risks", mode="before")
    @classmethod
    def _coerce_str_list(cls, v):
        """qwen3 sometimes returns list[dict] instead of list[str] — flatten to string."""
        if not isinstance(v, list):
            return v
        result = []
        for item in v:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                # Pick the most descriptive value in the dict
                result.append(next(iter(item.values()), str(item)))
            else:
                result.append(str(item))
        return result

    @property
    def project_name(self) -> str:
        return self.summary[:60] if self.summary else "project"

    def needs_backend(self) -> bool:
        ts = " ".join(self.tech_stack).lower()
        return any(k in ts for k in (".net", "asp", "c#", "backend", "api", "node", "django", "fastapi", "python", "flask", "express"))

    def needs_database(self) -> bool:
        return bool(self.tables) or any(
            k in " ".join(self.tech_stack).lower() for k in ("mysql", "postgres", "sqlite", "sql")
        )

    def needs_frontend(self) -> bool:
        ts = " ".join(self.tech_stack).lower()
        return any(k in ts for k in ("flutter", "react", "vue", "angular", "frontend", "mobile"))
