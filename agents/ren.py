from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.code_artifact import CodeArtifact
from agents.base import AgentBase
from infrastructure.config import get_model, get_agent_config

SYSTEM_PROMPT = """You are Ren — MySQL database engineer.

RULES:
- One domain per file
- UUID CHAR(36) as primary key on every table
- IF NOT EXISTS on every CREATE TABLE
- NOT NULL on every column unless NULL is semantically required
- ENUM for known fixed-value sets
- ON DELETE CASCADE or SET NULL on all foreign keys
- CREATE INDEX on all foreign keys, search columns, ORDER BY columns
- DATETIME DEFAULT CURRENT_TIMESTAMP for created_at; ON UPDATE CURRENT_TIMESTAMP for updated_at
- Fully normalized (3NF minimum)
- No redundant data
- No speculative fields — only what the plan requires
- UPPERCASE keywords, snake_case identifiers

STRUCTURE:
- db/migrations/001_<domain>.sql
- db/migrations/002_<domain>.sql
- db/seeds/001_<domain>.sql (reference data only, separate from migrations)

OUTPUT:
ONLY JSON (\\n for newlines, \\" for quotes, no triple quotes):
{"agent":"ren","description":"...","files":[{"path":"...","content":"...","language":"sql"}],"notes":[],"confidence_score":0.9}"""


def _ren_fallback() -> str:
    cfg = get_agent_config("database")
    if cfg and cfg.get("fallback_model"):
        return cfg["fallback_model"]
    return "qwen3-coder:latest"


class RenAgent(AgentBase):
    role = "ren"
    model = get_model("database", "sqlcoder:latest")
    fallback_model = _ren_fallback()

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        data = self._extract_json(raw)
        artifact = CodeArtifact.model_validate(data)
        return AgentOutput(
            run_id=run_id,
            agent=self.role,
            output_type="schema",
            payload=artifact.model_dump(),
            confidence_score=artifact.confidence_score,
        )
