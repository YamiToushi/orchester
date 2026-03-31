from __future__ import annotations

import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from infrastructure.models import Message


class MessageRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, project_id: str, role: str, content: str) -> Message:
        message = Message(
            id=str(uuid.uuid4()),
            project_id=project_id,
            role=role,
            content=content,
        )
        self.session.add(message)
        await self.session.commit()
        return message

    async def list_by_project(self, project_id: str) -> list[Message]:
        result = await self.session.execute(
            select(Message).where(Message.project_id == project_id).order_by(Message.created_at)
        )
        return list(result.scalars().all())
