from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.mysql import insert as mysql_insert

from infrastructure.models import OrchestrKnowledge, CeoProfile


class KnowledgeRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    # ── Knowledge facts ──────────────────────────────────────────────────────

    async def upsert(
        self,
        category: str,
        topic: str,
        fact: str,
        agent: str | None = None,
        source_project_id: str | None = None,
        confidence: float = 0.8,
    ) -> None:
        """
        Insert a new knowledge fact, or update an existing one with the same
        (agent, topic) pair so the knowledge base doesn't grow stale duplicates.
        """
        # Try to find an existing row with the same agent + topic
        stmt = select(OrchestrKnowledge).where(
            OrchestrKnowledge.agent == agent,
            OrchestrKnowledge.topic == topic,
        )
        result = await self.session.execute(stmt)
        existing = result.scalars().first()

        if existing:
            existing.fact = fact
            existing.category = category
            existing.confidence = confidence
            if source_project_id:
                existing.source_project_id = source_project_id
            existing.updated_at = datetime.utcnow()
        else:
            self.session.add(OrchestrKnowledge(
                id=str(uuid.uuid4()),
                category=category,
                agent=agent,
                topic=topic,
                fact=fact,
                confidence=confidence,
                source_project_id=source_project_id,
            ))
        await self.session.commit()

    async def get_for_agent(self, agent: str, limit: int = 20) -> list[dict]:
        """Return knowledge specific to this agent, newest first."""
        stmt = (
            select(OrchestrKnowledge)
            .where(OrchestrKnowledge.agent == agent)
            .order_by(OrchestrKnowledge.updated_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [_row_to_dict(r) for r in result.scalars().all()]

    async def get_global(self, limit: int = 30) -> list[dict]:
        """Return global knowledge (agent IS NULL), newest first."""
        stmt = (
            select(OrchestrKnowledge)
            .where(OrchestrKnowledge.agent.is_(None))
            .order_by(OrchestrKnowledge.updated_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [_row_to_dict(r) for r in result.scalars().all()]

    async def get_by_topic(self, topic: str) -> list[dict]:
        """Return all facts matching a topic keyword (partial match)."""
        stmt = (
            select(OrchestrKnowledge)
            .where(OrchestrKnowledge.topic.contains(topic))
            .order_by(OrchestrKnowledge.confidence.desc())
        )
        result = await self.session.execute(stmt)
        return [_row_to_dict(r) for r in result.scalars().all()]

    # ── CEO profile ──────────────────────────────────────────────────────────

    async def profile_set(self, key: str, value: str) -> None:
        """Upsert a key/value pair in the CEO profile."""
        stmt = select(CeoProfile).where(CeoProfile.key_name == key)
        result = await self.session.execute(stmt)
        existing = result.scalars().first()
        if existing:
            existing.value = value
            existing.updated_at = datetime.utcnow()
        else:
            self.session.add(CeoProfile(key_name=key, value=value))
        await self.session.commit()

    async def profile_get_all(self) -> dict[str, str]:
        """Return the full CEO profile as a plain dict."""
        result = await self.session.execute(select(CeoProfile))
        return {row.key_name: row.value for row in result.scalars().all()}


def _row_to_dict(row: OrchestrKnowledge) -> dict:
    return {
        "category": row.category,
        "agent": row.agent,
        "topic": row.topic,
        "fact": row.fact,
        "confidence": float(row.confidence),
    }
