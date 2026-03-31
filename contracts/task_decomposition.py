from __future__ import annotations
from pydantic import BaseModel


class SubTask(BaseModel):
    title: str
    description: str
    assigned_agent: str  # yoru, akira, ryo, hana, ren, sora, yuki, yosu, kiro, shin, kurai
    depends_on: list[str] = []  # titles of tasks this depends on


class TaskDecomposition(BaseModel):
    project_name: str
    project_description: str
    tech_stack: list[str]
    subtasks: list[SubTask]
    estimated_complexity: str  # "low", "medium", "high"
    confidence_score: float = 0.8
