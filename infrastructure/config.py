from __future__ import annotations
import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── CEO / user identity ───────────────────────────────────────────────────────
CEO_NAME: str = os.environ.get("CEO_NAME", "").strip()

# ── Workspace ─────────────────────────────────────────────────────────────────
WORKSPACE_PATH: Path = Path(os.environ.get("WORKSPACE_PATH", "D:/work"))

# ── Agents ────────────────────────────────────────────────────────────────────
_AGENTS_CONFIG_PATH = Path(__file__).parent.parent / "config" / "agents.json"


def load_agents_config() -> list[dict]:
    """Load agent definitions from config/agents.json."""
    if not _AGENTS_CONFIG_PATH.exists():
        return []
    with open(_AGENTS_CONFIG_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("agents", [])


def get_agent_config(key: str) -> dict | None:
    """Return config for one agent by key, or None if not found."""
    for agent in load_agents_config():
        if agent.get("key") == key:
            return agent
    return None


def get_model(key: str, fallback: str = "qwen3:latest") -> str:
    cfg = get_agent_config(key)
    return cfg.get("model", fallback) if cfg else fallback


def get_display_name(key: str, fallback: str = "") -> str:
    cfg = get_agent_config(key)
    return cfg.get("display_name", fallback) if cfg else fallback


def get_ollama_url(key: str) -> str:
    cfg = get_agent_config(key)
    if cfg and cfg.get("ollama_url"):
        return cfg["ollama_url"]
    return os.environ.get("OLLAMA_URL", "http://localhost:11434")
