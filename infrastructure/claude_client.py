from __future__ import annotations

from claude_agent_sdk import query, ClaudeAgentOptions, ResultMessage
from contracts.kurai_decision import KuraiDecision


class ClaudeClient:
    """Wraps claude-agent-sdk for Kurai. Authenticated via claude.ai session — no API key needed."""

    async def complete(self, system_prompt: str, user_message: str) -> str:
        options = ClaudeAgentOptions(
            system_prompt=system_prompt,
            max_turns=1,
        )
        full_prompt = user_message
        result_text = ""
        async for message in query(prompt=full_prompt, options=options):
            if isinstance(message, ResultMessage):
                result_text = message.result or ""
                break
        return result_text

    async def get_kurai_decision(self, system_prompt: str, architecture_json: str) -> KuraiDecision:
        from agents.base import AgentBase
        raw = await self.complete(system_prompt, architecture_json)
        data = AgentBase._extract_json(raw)
        return KuraiDecision.model_validate(data)
