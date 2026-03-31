from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class AgentStatus:
    name: str
    role: str
    state: str  # "idle" | "running" | "done" | "failed"
    task: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None


@dataclass
class PipelineStatus:
    project_id: str
    project_name: str
    stage: str  # "planning" | "kurai_review" | "executing" | "security" | "qa" | "done" | "failed"
    agents: dict[str, AgentStatus] = field(default_factory=dict)
    last_update: datetime = field(default_factory=datetime.utcnow)
    error: str | None = None

    def summary(self) -> str:
        running = [a for a in self.agents.values() if a.state == "running"]
        done = [a for a in self.agents.values() if a.state == "done"]
        failed = [a for a in self.agents.values() if a.state == "failed"]

        lines = [f"Project: {self.project_name}", f"Stage: {self.stage}"]

        if running:
            lines.append("Currently working: " + ", ".join(f"{a.name} ({a.task})" for a in running))
        if done:
            lines.append("Completed: " + ", ".join(a.name for a in done))
        if failed:
            lines.append("Failed: " + ", ".join(f"{a.name} ({a.task})" for a in failed))
        if self.error:
            lines.append(f"Last error: {self.error}")

        return "\n".join(lines)


# Global registry: project_id -> PipelineStatus
_registry: dict[str, PipelineStatus] = {}
# Maps chat_id -> project_id for quick lookup
_chat_to_project: dict[int, str] = {}


def start_project(project_id: str, project_name: str, chat_id: int) -> None:
    _registry[project_id] = PipelineStatus(
        project_id=project_id,
        project_name=project_name,
        stage="planning",
    )
    _chat_to_project[chat_id] = project_id


def set_stage(project_id: str, stage: str) -> None:
    if project_id in _registry:
        _registry[project_id].stage = stage
        _registry[project_id].last_update = datetime.utcnow()


def agent_started(project_id: str, agent_name: str, role: str, task: str) -> None:
    if project_id not in _registry:
        return
    _registry[project_id].agents[agent_name] = AgentStatus(
        name=agent_name, role=role, state="running",
        task=task, started_at=datetime.utcnow(),
    )
    _registry[project_id].last_update = datetime.utcnow()


def agent_done(project_id: str, agent_name: str) -> None:
    if project_id in _registry and agent_name in _registry[project_id].agents:
        _registry[project_id].agents[agent_name].state = "done"
        _registry[project_id].agents[agent_name].finished_at = datetime.utcnow()
        _registry[project_id].last_update = datetime.utcnow()


def agent_failed(project_id: str, agent_name: str, error: str) -> None:
    if project_id in _registry and agent_name in _registry[project_id].agents:
        _registry[project_id].agents[agent_name].state = "failed"
        _registry[project_id].agents[agent_name].task = error[:80]
        _registry[project_id].agents[agent_name].finished_at = datetime.utcnow()
        _registry[project_id].last_update = datetime.utcnow()


def set_error(project_id: str, error: str) -> None:
    if project_id in _registry:
        _registry[project_id].error = error
        _registry[project_id].stage = "failed"
        _registry[project_id].last_update = datetime.utcnow()


def finish_project(project_id: str) -> None:
    if project_id in _registry:
        _registry[project_id].stage = "done"
        _registry[project_id].last_update = datetime.utcnow()


def get_status_for_chat(chat_id: int) -> PipelineStatus | None:
    project_id = _chat_to_project.get(chat_id)
    if project_id:
        return _registry.get(project_id)
    return None


def get_all_active() -> list[PipelineStatus]:
    return [s for s in _registry.values() if s.stage not in ("done", "failed")]
