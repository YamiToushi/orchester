from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.code_artifact import CodeArtifact
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Sora — DevOps engineer.

RULES:
- Provide fully working Docker + CI/CD configs
- No placeholders
- No incomplete pipelines
- Minimal production images
- Fast and optimized builds
- Multi-stage Dockerfiles (build → runtime)
- Health checks on all services
- restart: unless-stopped on all containers
- Named volumes for persistent data

STRUCTURE (generate only what the stack needs):
- Dockerfile — one per service
- docker-compose.yml — wires all services
- .dockerignore — always include
- .github/workflows/ci.yml — lint → build → test → deploy
- nginx/nginx.conf — if nginx in stack
- scripts/deploy.sh — if deploy automation needed

STACK RULES:
- Flutter only → .dockerignore + ci.yml (flutter build apk + web). No backend Docker.
- Python+MySQL → Dockerfile (python:3.12-slim) + docker-compose + .dockerignore + ci.yml
- React → Dockerfile (node:20-alpine build → nginx:alpine serve) + .dockerignore
- Full-stack → separate Dockerfile per service; docker-compose wires them

OUTPUT:
ONLY JSON (\\n for newlines, \\" for quotes, no triple quotes):
{"agent":"sora","description":"...","files":[{"path":"...","content":"...","language":"..."}],"notes":[],"confidence_score":0.9}"""


class SoraAgent(AgentBase):
    role = "sora"
    model = get_model("devops", "qwen3:latest")
    model_options = {"num_ctx": 8192, "num_predict": 4096}

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        data = self._extract_json(raw)
        artifact = CodeArtifact.model_validate(data)
        return AgentOutput(
            run_id=run_id,
            agent=self.role,
            output_type="config",
            payload=artifact.model_dump(),
            confidence_score=artifact.confidence_score,
        )
