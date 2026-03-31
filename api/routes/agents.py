from __future__ import annotations

from fastapi import APIRouter
from infrastructure.ollama_client import OllamaClient

router = APIRouter(prefix="/agents", tags=["agents"])

ROSTER = [
    {"name": "yoru",  "role": "Manager",   "model": "qwen2.5:7b",          "provider": "ollama"},
    {"name": "akira", "role": "Architect",  "model": "deepseek-r1:latest",  "provider": "ollama"},
    {"name": "hana",  "role": "Frontend",   "model": "qwen2.5-coder:7b",    "provider": "ollama"},
    {"name": "ren",   "role": "Database",   "model": "sqlcoder:latest",     "provider": "ollama"},
    {"name": "sora",  "role": "DevOps",     "model": "qwen2.5:7b",          "provider": "ollama"},
    {"name": "yuki",  "role": "Design",     "model": "qwen2.5:7b",          "provider": "ollama"},
    {"name": "yosu",  "role": "QA",         "model": "qwen2.5:7b",          "provider": "ollama"},
    {"name": "kiro",  "role": "Debugger",   "model": "deepseek-r1:latest",  "provider": "ollama"},
    {"name": "shin",  "role": "Security",   "model": "codellama:latest",    "provider": "ollama"},
    {"name": "kurai", "role": "CTO",        "model": "claude-via-sdk",      "provider": "claude"},
]


@router.get("")
async def list_agents():
    client = OllamaClient()
    available_models = await client.list_models()

    result = []
    for agent in ROSTER:
        if agent["provider"] == "claude":
            status = "available"
        else:
            is_available = any(m.startswith(agent["model"].split(":")[0]) for m in available_models)
            status = "available" if is_available else "not_loaded"
        result.append({**agent, "status": status})

    return {"agents": result}
