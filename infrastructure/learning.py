"""
Self-learning engine for the Orchester agent system.

Four public coroutines:
  - extract_yami_profile()      — run after long conversations; extracts facts about the CEO
  - extract_project_lessons()   — run after a project completes; extracts tech decisions
  - build_memory_context()      — called before every agent LLM call; returns injected text
  - query_team_capabilities()   — asks each real agent what they can do; saves to DB
"""
from __future__ import annotations

import json
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from infrastructure.ollama_client import OllamaClient, OllamaMessage
from infrastructure.repositories.knowledge_repo import KnowledgeRepository
import infrastructure.vector_memory as vmem

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────

_PROFILE_EXTRACTION_PROMPT = """\
You are an analyst reading a conversation between the CEO and Yoru (the AI project manager).
Extract NEW facts about the CEO: their preferences, communication style, working patterns, personal details they shared.
Return ONLY valid JSON — a list of objects:
[
  {"key": "short_snake_case_key", "value": "concise fact about the CEO"}
]
Rules:
- Only include clear, actionable, non-obvious facts (skip generic things like "CEO uses AI")
- Max 10 items
- If nothing useful found, return []
- No explanation, no markdown, just the JSON array
"""

_LESSON_EXTRACTION_PROMPT = """\
You are a technical analyst reviewing a completed software project by the dev team.
Extract key architectural decisions, patterns, and lessons learned.
Return ONLY valid JSON — a list of objects:
[
  {
    "agent": "agent_name or null for global",
    "category": "tech_pattern|project_lesson|agent_learning",
    "topic": "short_topic_slug",
    "fact": "concise one-sentence fact",
    "confidence": 0.0-1.0
  }
]
Agents: akira, ryo, hana, ren, sora, yuki, yosu, kiro, shin, kurai
Rules:
- Be specific: "CEO chose MySQL over PostgreSQL" not "a database was used"
- Include per-agent learnings (what patterns each agent used)
- Max 15 items
- If nothing useful, return []
- No explanation, no markdown, just the JSON array
"""


# ── Public API ────────────────────────────────────────────────────────────────

async def extract_yami_profile(
    conversation_history: list[OllamaMessage],
    ollama: OllamaClient,
    session: AsyncSession,
) -> None:
    """
    After a conversation session, scan it and extract facts about the CEO into ceo_profile.
    Only runs if the conversation has at least 10 messages (to avoid noise from short chats).
    """
    from infrastructure.config import get_model
    if len(conversation_history) < 10:
        return

    # Build a readable transcript
    transcript_lines = [
        f"{m.role.upper()}: {m.content}" for m in conversation_history[-40:]  # last 40 msgs max
    ]
    transcript = "\n".join(transcript_lines)

    try:
        profile_model = get_model("manager", "qwen3:latest")
        raw = await ollama.chat(
            profile_model,
            [
                OllamaMessage(role="system", content=_PROFILE_EXTRACTION_PROMPT),
                OllamaMessage(role="user", content=f"Conversation:\n{transcript}"),
            ],
            options={"temperature": 0},
        )
        facts: list[dict] = _parse_json_list(raw)
        if not facts:
            return

        repo = KnowledgeRepository(session)
        for item in facts:
            key = item.get("key", "").strip()
            value = item.get("value", "").strip()
            if key and value:
                await repo.profile_set(key, value)
                vmem.store_profile(key, value)
                logger.info("CEO profile updated: %s = %s", key, value[:60])
    except Exception as e:
        logger.warning("extract_yami_profile failed: %s", e)


async def extract_project_lessons(
    project_id: str,
    project_name: str,
    tech_stack: list[str],
    agent_outputs_summary: str,
    ollama: OllamaClient,
    session: AsyncSession,
) -> None:
    """
    After a project completes, extract lessons and tech decisions into orchester_knowledge.
    agent_outputs_summary: a plain-text summary of what each agent produced.
    """
    from infrastructure.config import get_model
    context = (
        f"Project: {project_name}\n"
        f"Tech stack: {', '.join(tech_stack)}\n\n"
        f"Agent outputs:\n{agent_outputs_summary}"
    )

    try:
        lesson_model = get_model("manager", "qwen3:latest")
        raw = await ollama.chat(
            lesson_model,
            [
                OllamaMessage(role="system", content=_LESSON_EXTRACTION_PROMPT),
                OllamaMessage(role="user", content=context),
            ],
            options={"temperature": 0},
        )
        lessons: list[dict] = _parse_json_list(raw)
        if not lessons:
            return

        repo = KnowledgeRepository(session)
        for item in lessons:
            agent = item.get("agent") or None
            category = item.get("category", "project_lesson")
            topic = item.get("topic", "").strip()
            fact = item.get("fact", "").strip()
            confidence = float(item.get("confidence", 0.8))

            if not topic or not fact:
                continue
            if category not in ("user_pref", "tech_pattern", "project_lesson", "agent_learning", "communication"):
                category = "project_lesson"

            await repo.upsert(
                category=category,
                topic=topic,
                fact=fact,
                agent=agent,
                source_project_id=project_id,
                confidence=confidence,
            )
            vmem.store_knowledge(
                fact=fact,
                topic=topic,
                category=category,
                agent=agent,
                confidence=confidence,
                source_project_id=project_id,
            )
            logger.info("Knowledge stored [%s/%s]: %s", agent or "global", topic, fact[:60])
    except Exception as e:
        logger.warning("extract_project_lessons failed: %s", e)


async def build_memory_context(
    agent_name: str,
    session: AsyncSession,
    task_hint: str = "",
) -> str:
    """
    Load semantically relevant memories for an agent using ChromaDB vector search.
    Falls back to SQL keyword retrieval if ChromaDB has no data yet.
    Returns a formatted string ready for injection into a system prompt.
    """
    from infrastructure.config import CEO_NAME
    ceo_label = CEO_NAME or "the CEO"
    try:
        query = task_hint or agent_name
        knowledge_facts = vmem.query_knowledge(query, agent=agent_name, n_results=20)
        profile_facts = vmem.query_profile(query, n_results=12)

        # ChromaDB had no data — fall back to SQL for warmup period
        if not knowledge_facts and not profile_facts:
            return await _build_memory_context_sql(agent_name, session)

        lines: list[str] = []

        if profile_facts:
            lines.append(f"What I know about {ceo_label}:")
            for f in profile_facts:
                lines.append(f"  - {f['key'].replace('_', ' ')}: {f['value']}")

        # Split into agent-specific and global
        agent_specific = [f for f in knowledge_facts if f["agent"] == agent_name]
        global_facts = [f for f in knowledge_facts if f["agent"] != agent_name]

        if global_facts:
            lines.append("Project knowledge:")
            for f in global_facts[:10]:
                lines.append(f"  - [{f['topic']}] {f['fact']}")

        if agent_specific:
            lines.append(f"My ({agent_name}) learned patterns:")
            for f in agent_specific[:10]:
                lines.append(f"  - [{f['topic']}] {f['fact']}")

        return "\n".join(lines) if lines else ""
    except Exception as e:
        logger.warning("build_memory_context failed for %s: %s", agent_name, e)
        return ""


async def _build_memory_context_sql(agent_name: str, session: AsyncSession) -> str:
    """SQL-based fallback for build_memory_context when ChromaDB is empty."""
    from infrastructure.config import CEO_NAME
    ceo_label = CEO_NAME or "the CEO"
    try:
        repo = KnowledgeRepository(session)
        global_facts = await repo.get_global(limit=20)
        agent_facts = await repo.get_for_agent(agent_name, limit=15)
        profile = await repo.profile_get_all()

        lines: list[str] = []
        if profile:
            lines.append(f"What I know about {ceo_label}:")
            for key, value in list(profile.items())[:15]:
                lines.append(f"  - {key.replace('_', ' ')}: {value}")
        if global_facts:
            lines.append("Global project knowledge:")
            for f in global_facts:
                lines.append(f"  - [{f['topic']}] {f['fact']}")
        if agent_facts:
            lines.append(f"My ({agent_name}) learned patterns:")
            for f in agent_facts:
                lines.append(f"  - [{f['topic']}] {f['fact']}")
        return "\n".join(lines) if lines else ""
    except Exception as e:
        logger.warning("_build_memory_context_sql failed for %s: %s", agent_name, e)
        return ""


# ── Agent capability introspection ───────────────────────────────────────────

# The exact prompt each agent receives — they answer in plain text, not JSON
_CAPABILITY_QUERY = (
    "You are {name}. In 3-5 sentences, describe exactly:\n"
    "1. What you produce (output format, files, or reports)\n"
    "2. What technologies, languages, or frameworks you work with\n"
    "3. What you DO NOT do (clear boundaries)\n"
    "Be precise. No fluff."
)

# Hardcoded fallback for Kurai (Claude SDK, can't query like Ollama agents)
_KURAI_CAPABILITY = (
    "Kurai is the CTO. Evaluates architecture plans and produces a KuraiDecision: "
    "approved, rejected, or conditional with specific required changes. "
    "Also sets implementation strategy: folder name, state management choice (setState/Cubit/BLoC), "
    "recommended packages, and key architectural decisions. "
    "Does NOT write code. Does NOT run tools. Final authority on architecture."
)


async def query_team_capabilities(
    ollama: OllamaClient,
    session: AsyncSession,
    on_progress: "Callable[[str], Awaitable[None]] | None" = None,
) -> list[dict]:
    """
    Ask each real agent what they can do. Saves every answer to orchester_knowledge
    under category='agent_learning', topic='capabilities', agent=<name>.
    Returns list of {name, capability} dicts for display.
    """
    from typing import Callable, Awaitable
    from infrastructure.config import load_agents_config, get_model as _get_model
    repo = KnowledgeRepository(session)
    results: list[dict] = []

    agents_cfg = load_agents_config()

    # Kurai first — hardcoded (no Ollama call needed)
    await repo.upsert(
        category="agent_learning",
        topic="capabilities",
        fact=_KURAI_CAPABILITY,
        agent="cto",
        confidence=1.0,
    )
    vmem.store_knowledge(
        fact=_KURAI_CAPABILITY,
        topic="capabilities",
        category="agent_learning",
        agent="cto",
        confidence=1.0,
        source_project_id=None,
    )
    results.append({"name": "Kurai", "capability": _KURAI_CAPABILITY})
    if on_progress:
        await on_progress("kurai")

    for agent in agents_cfg:
        key = agent.get("key", "")
        backend = agent.get("backend", "ollama")
        display = agent.get("display_name", key)
        model = agent.get("model")
        role_desc = agent.get("role", "").split("—")[-1].strip() if "—" in agent.get("role", "") else agent.get("role", "")

        # Skip non-ollama agents (already handled above for CTO) and manager (Yoru handles orchestration)
        if backend != "ollama" or not model or key == "manager":
            continue

        prompt = _CAPABILITY_QUERY.format(name=f"{display}, {role_desc}")
        try:
            raw = await ollama.chat(
                model,
                [
                    OllamaMessage(role="system", content="Answer precisely and concisely."),
                    OllamaMessage(role="user", content=prompt),
                ],
                options={"num_ctx": 4096, "num_predict": 512},
            )
            # Strip <think> blocks (qwen3 reasoning mode)
            import re as _re
            capability = _re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()

            await repo.upsert(
                category="agent_learning",
                topic="capabilities",
                fact=capability,
                agent=key,
                confidence=0.95,
            )
            vmem.store_knowledge(
                fact=capability,
                topic="capabilities",
                category="agent_learning",
                agent=key,
                confidence=0.95,
                source_project_id=None,
            )
            results.append({"name": display, "capability": capability})
            logger.info("Capabilities saved for %s", display)
        except Exception as e:
            logger.warning("query_team_capabilities failed for %s: %s", display, e)
            results.append({"name": display, "capability": f"[query failed: {e}]"})

        if on_progress:
            await on_progress(key)

    return results


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json_list(raw: str) -> list[dict]:
    """Extract the first JSON array from LLM output, tolerating markdown fences and think blocks."""
    import re as _re
    text = raw.strip()
    # Strip <think>...</think> blocks (qwen3 / deepseek-r1 thinking mode)
    text = _re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    # Strip markdown code block if present
    if "```" in text:
        import re
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            text = match.group(1).strip()

    # Find the first '[' and last ']'
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        result = json.loads(text[start:end + 1])
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass
    return []
