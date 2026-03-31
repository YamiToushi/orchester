from __future__ import annotations

import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from infrastructure.models import Project


class ProjectRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, name: str, description: str, telegram_chat_id: int) -> Project:
        project = Project(
            id=str(uuid.uuid4()),
            name=name,
            description=description,
            telegram_chat_id=telegram_chat_id,
        )
        self.session.add(project)
        await self.session.commit()
        await self.session.refresh(project)
        return project

    async def get(self, project_id: str) -> Project | None:
        result = await self.session.execute(select(Project).where(Project.id == project_id))
        return result.scalar_one_or_none()

    async def list_by_chat(self, telegram_chat_id: int) -> list[Project]:
        result = await self.session.execute(
            select(Project).where(Project.telegram_chat_id == telegram_chat_id).order_by(Project.created_at.desc())
        )
        return list(result.scalars().all())

    async def update_status(self, project_id: str, status: str) -> None:
        project = await self.get(project_id)
        if project:
            project.status = status
            await self.session.commit()

    async def increment_iteration(self, project_id: str) -> int:
        project = await self.get(project_id)
        if project:
            project.iteration += 1
            await self.session.commit()
            return project.iteration
        return 0
