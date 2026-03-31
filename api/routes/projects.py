from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from infrastructure.database import get_session
from infrastructure.models import Project, AgentRun, AgentOutput, KuraiDecision, SecurityFinding
from infrastructure.repositories.project_repo import ProjectRepository

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("")
async def list_projects(session: AsyncSession = Depends(get_session)):
    result = await session.execute(select(Project).order_by(Project.created_at.desc()))
    projects = result.scalars().all()
    return {"projects": [
        {
            "id": p.id, "name": p.name, "status": p.status,
            "iteration": p.iteration, "created_at": p.created_at.isoformat(),
        }
        for p in projects
    ]}


@router.get("/{project_id}")
async def get_project(project_id: str, session: AsyncSession = Depends(get_session)):
    repo = ProjectRepository(session)
    project = await repo.get(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return {
        "id": project.id, "name": project.name, "status": project.status,
        "iteration": project.iteration, "max_iterations": project.max_iterations,
        "created_at": project.created_at.isoformat(),
    }


@router.get("/{project_id}/artifacts")
async def get_artifacts(project_id: str, session: AsyncSession = Depends(get_session)):
    result = await session.execute(
        select(AgentOutput)
        .join(AgentRun, AgentOutput.run_id == AgentRun.id)
        .where(AgentRun.project_id == project_id)
        .order_by(AgentOutput.created_at)
    )
    outputs = result.scalars().all()
    return {"artifacts": [
        {
            "run_id": o.run_id, "output_type": o.output_type,
            "confidence_score": float(o.confidence_score or 0),
            "created_at": o.created_at.isoformat(),
        }
        for o in outputs
    ]}


@router.get("/{project_id}/security")
async def get_security(project_id: str, session: AsyncSession = Depends(get_session)):
    result = await session.execute(
        select(SecurityFinding).where(SecurityFinding.project_id == project_id)
        .order_by(SecurityFinding.severity)
    )
    findings = result.scalars().all()
    return {"findings": [
        {
            "id": f.id, "severity": f.severity, "category": f.category,
            "description": f.description, "is_blocking": f.is_blocking,
            "resolved": f.resolved,
        }
        for f in findings
    ]}


@router.get("/{project_id}/decisions")
async def get_decisions(project_id: str, session: AsyncSession = Depends(get_session)):
    result = await session.execute(
        select(KuraiDecision).where(KuraiDecision.project_id == project_id)
        .order_by(KuraiDecision.created_at)
    )
    decisions = result.scalars().all()
    return {"decisions": [
        {
            "id": d.id, "decision": d.decision, "rationale": d.rationale,
            "conditions": d.conditions, "created_at": d.created_at.isoformat(),
        }
        for d in decisions
    ]}
