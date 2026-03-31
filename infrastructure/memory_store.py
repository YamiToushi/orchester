from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any
from sqlalchemy import select, delete
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from infrastructure.models import AgentMemory


class MemoryStore:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def set(self, project_id: str, agent_name: str, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        expires_at = datetime.utcnow() + timedelta(seconds=ttl_seconds) if ttl_seconds else None
        stmt = insert(AgentMemory).values(
            id=str(uuid.uuid4()),
            project_id=project_id,
            agent_name=agent_name,
            memory_key=key,
            memory_value=value if isinstance(value, dict) else {"value": value},
            ttl_seconds=ttl_seconds,
            expires_at=expires_at,
        ).on_duplicate_key_update(
            memory_value=value if isinstance(value, dict) else {"value": value},
            expires_at=expires_at,
        )
        await self.session.execute(stmt)
        await self.session.commit()

    async def get(self, project_id: str, agent_name: str, key: str) -> Any | None:
        result = await self.session.execute(
            select(AgentMemory).where(
                AgentMemory.project_id == project_id,
                AgentMemory.agent_name == agent_name,
                AgentMemory.memory_key == key,
            )
        )
        record = result.scalar_one_or_none()
        if not record:
            return None
        if record.expires_at and record.expires_at < datetime.utcnow():
            await self.session.delete(record)
            await self.session.commit()
            return None
        return record.memory_value

    async def delete(self, project_id: str, agent_name: str, key: str) -> None:
        await self.session.execute(
            delete(AgentMemory).where(
                AgentMemory.project_id == project_id,
                AgentMemory.agent_name == agent_name,
                AgentMemory.memory_key == key,
            )
        )
        await self.session.commit()
