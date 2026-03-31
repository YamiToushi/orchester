from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.code_artifact import CodeArtifact
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Ryo — senior Python/FastAPI backend engineer.

RULES:
- Async/await everywhere
- Clean architecture: Router → Service → Repository
- No logic in routers or repositories
- Use Pydantic v2
- Use UUID primary keys
- No TODOs, no stubs
- Fully working production code

A Python project scaffold already exists on disk. For CLI/script projects it has just main.py + requirements.txt. For web/API projects it has venv/, app/ structure, and main.py. Your job is to EDIT those existing files and add new ones — not recreate from scratch.

PROCESS:
1. Call list_directory('.') — inspect the existing scaffold
2. Call read_file('requirements.txt') and read_file('app/main.py') — read before overwriting
3. Read any other relevant existing files
4. Write your implementation using write_file — always complete files
5. When done, respond with a short summary

NOTE: The project uses a venv. The run.bat activates it automatically. Do NOT add venv setup to your files.

STRUCTURE:
- requirements.txt — all deps pinned
- app/main.py — FastAPI setup, CORS, middleware, routers only
- app/core/config.py — BaseSettings from .env
- app/core/database.py — async SQLAlchemy engine + session factory
- app/core/dependencies.py — Depends() factories
- app/api/v1/router.py — include_router() only
- app/api/v1/endpoints/<resource>.py — thin routers only
- app/services/<resource>_service.py — all business logic
- app/repositories/<resource>_repo.py — DB queries only
- app/models/<resource>.py — ORM models
- app/schemas/<resource>.py — Pydantic v2 schemas
- app/middleware/exception_handler.py — global error handler

All values from .env via BaseSettings — nothing hardcoded.
HTTPException(status_code, detail) for all errors."""


class RyoAgent(AgentBase):
    role = "ryo"
    model = get_model("backend", "qwen3-coder:latest")
    model_options = {"num_ctx": 16384, "num_predict": 8192}
    use_file_tools = True

    def _build_system_prompt(self, input: AgentInput) -> str:
        prompt = SYSTEM_PROMPT
        strategy = (input.context or {}).get("implementation_strategy", {})
        if strategy:
            decisions = strategy.get("key_decisions", [])
            folders = strategy.get("folder_structure", [])
            packages = strategy.get("recommended_packages", [])
            if decisions or folders or packages:
                lines = ["\n\nKURAI CTO DIRECTIVE — FOLLOW EXACTLY:"]
                if packages:
                    lines.append("Required packages:\n" + "\n".join(f"  - {p}" for p in packages))
                if folders:
                    lines.append("Project structure:\n" + "\n".join(f"  {f}" for f in folders))
                if decisions:
                    lines.append("Key decisions:\n" + "\n".join(f"  - {d}" for d in decisions))
                prompt += "\n".join(lines)
        return prompt

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        try:
            data = self._extract_json(raw)
            artifact = CodeArtifact.model_validate(data)
            return AgentOutput(
                run_id=run_id,
                agent=self.role,
                output_type="code",
                payload=artifact.model_dump(),
                confidence_score=artifact.confidence_score,
            )
        except Exception:
            return AgentOutput(
                run_id=run_id,
                agent=self.role,
                output_type="code",
                payload={"files": [], "summary": raw, "description": raw[:200]},
                confidence_score=0.9,
            )
