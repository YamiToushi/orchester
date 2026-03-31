from __future__ import annotations

import html

from contracts.architecture_plan import ArchitecturePlan
from contracts.task_decomposition import TaskDecomposition


def _e(text: str) -> str:
    """HTML-escape a string for safe use in Telegram HTML messages."""
    return html.escape(str(text))


def format_plan(decomposition: TaskDecomposition, plan: ArchitecturePlan) -> str:
    services = "\n".join(f"  • {_e(s.name)} ({_e(s.technology)})" for s in plan.services)
    tables = "\n".join(f"  • {_e(t.name)}" for t in plan.tables) or "  None"
    endpoints = "\n".join(f"  • {_e(e.method)} {_e(e.path)}" for e in plan.endpoints[:8])
    more_endpoints = f"\n  ...and {len(plan.endpoints) - 8} more" if len(plan.endpoints) > 8 else ""
    risks = "\n".join(f"  ⚠️ {_e(r)}" for r in plan.risks) if plan.risks else "  None identified"
    complexity = _e(decomposition.estimated_complexity.upper())

    return (
        f"📋 <b>Architecture Plan — {_e(plan.summary[:80])}</b>\n\n"
        f"🔧 <b>Services:</b>\n{services}\n\n"
        f"🗄️ <b>Database Tables:</b>\n{tables}\n\n"
        f"🔌 <b>API Endpoints:</b>\n{endpoints}{more_endpoints}\n\n"
        f"⚡ <b>Complexity:</b> {complexity}\n"
        f"🎯 <b>Confidence:</b> {plan.confidence_score:.0%}\n\n"
        f"⚠️ <b>Risks:</b>\n{risks}\n\n"
        f"<i>Approve to start code generation, Edit to revise, or Reject to start over.</i>"
    )


def format_artifacts_summary(outputs: list) -> str:
    lines = ["🎉 <b>Pipeline Complete!</b>\n"]
    seen_agents: set[str] = set()
    for output in outputs:
        agent_name = output.agent
        if agent_name in seen_agents or output.output_type not in ("code",):
            continue
        seen_agents.add(agent_name)
        agent = _e(agent_name.capitalize())
        # files_written is populated by tool-based agents; files list for JSON-based agents
        written = output.payload.get("files_written") or output.payload.get("files", [])
        count = len(written)
        lines.append(f"• <b>{agent}</b>: {count} file(s) written")
    return "\n".join(lines)
