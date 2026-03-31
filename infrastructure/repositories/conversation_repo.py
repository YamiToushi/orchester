from __future__ import annotations

import uuid
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession
from infrastructure.models import YoruConversation
from infrastructure.ollama_client import OllamaMessage


class ConversationRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def append(self, chat_id: int, role: str, content: str) -> None:
        self.session.add(YoruConversation(
            id=str(uuid.uuid4()),
            telegram_chat_id=chat_id,
            role=role,
            content=content,
        ))
        await self.session.commit()

    async def load(self, chat_id: int, limit: int = 40) -> list[OllamaMessage]:
        result = await self.session.execute(
            select(YoruConversation)
            .where(YoruConversation.telegram_chat_id == chat_id)
            .order_by(YoruConversation.created_at.desc())
            .limit(limit)
        )
        rows = list(reversed(result.scalars().all()))
        return [OllamaMessage(role=r.role, content=r.content) for r in rows]

    async def clear(self, chat_id: int) -> None:
        await self.session.execute(
            delete(YoruConversation).where(YoruConversation.telegram_chat_id == chat_id)
        )
        await self.session.commit()
