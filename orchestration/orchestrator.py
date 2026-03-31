from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Callable, Awaitable
from sqlalchemy.ext.asyncio import AsyncSession

from contracts.agent_input import AgentInput, AgentOutputReference
from contracts.agent_output import AgentOutput
from contracts.architecture_plan import ArchitecturePlan
from contracts.task_decomposition import TaskDecomposition
from contracts.security_finding import SecurityReport
from contracts.qa_report import QaReport
from contracts.kurai_decision import Decision

from agents.yoru import YoruAgent
from agents.akira import AkiraAgent
from agents.ryo import RyoAgent
from agents.hana import HanaAgent
from agents.ren import RenAgent
from agents.sora import SoraAgent
from agents.yuki import YukiAgent
from agents.yosu import YosuAgent
from agents.kiro import KiroAgent
from agents.shin import ShinAgent
from agents.riku import RikuAgent

from orchestration.kurai_gate import KuraiGate
from orchestration.shin_gate import ShinGate
from orchestration.iteration_controller import IterationController
from orchestration.exceptions import PipelineAbortedException, SecurityGateException

from infrastructure.ollama_client import OllamaClient
from infrastructure.database import AsyncSessionFactory
from infrastructure.repositories.project_repo import ProjectRepository
from infrastructure.repositories.message_repo import MessageRepository
from infrastructure.workspace import WorkspaceService
from infrastructure.learning import extract_project_lessons
import bot.status_tracker as tracker


StatusCallback = Callable[[str, str], Awaitable[None]]


def _filter_real_issues(issues: list[str], project_dir: Path) -> list[str]:
    """
    Remove QA issues that reference file paths that don't exist on disk.
    Protects against Yosu hallucinating file paths like 'windows_forms/calculator.cs'.
    Issues with no detectable file path (pure logic complaints) are always kept.
    """
    real: list[str] = []
    for issue in issues:
        # Extract path candidate — part before first ':' or space
        candidate = issue.split(":")[0].strip()
        has_path_separator = "/" in candidate or "\\" in candidate
        has_extension = "." in candidate.split("/")[-1]
        if has_path_separator and has_extension:
            # Looks like a file path — verify it exists
            if not (project_dir / candidate).exists():
                continue  # hallucinated — skip
        real.append(issue)
    return real



# Limit concurrent Ollama calls — running 5 large models simultaneously exhausts GPU memory
_OLLAMA_SEMAPHORE = asyncio.Semaphore(2)


async def _run_agent_isolated(agent_cls, agent_input: AgentInput) -> AgentOutput:
    """Run a single agent in its own DB session, with a global concurrency cap."""
    async with _OLLAMA_SEMAPHORE:
        async with AsyncSessionFactory() as session:
            agent = agent_cls(session)
            return await agent.execute(agent_input)


async def _learn_from_project(
    project_id: str,
    project_name: str,
    tech_stack: list[str],
    outputs_summary: str,
    ollama: OllamaClient,
) -> None:
    """Run in background after project completion to persist lessons."""
    try:
        async with AsyncSessionFactory() as session:
            await extract_project_lessons(
                project_id=project_id,
                project_name=project_name,
                tech_stack=tech_stack,
                agent_outputs_summary=outputs_summary,
                ollama=ollama,
                session=session,
            )
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("_learn_from_project failed: %s", e)


class OrchestratorService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.project_repo = ProjectRepository(session)
        self.message_repo = MessageRepository(session)

        self.yoru = YoruAgent(session)
        self.akira = AkiraAgent(session)
        self.yosu = YosuAgent(session)
        self.kiro = KiroAgent(session)
        self.shin = ShinAgent(session)

        self.riku = RikuAgent(session)
        self.kurai_gate = KuraiGate(session)
        self.shin_gate = ShinGate(session)
        self.iteration_controller = IterationController(self.project_repo)
        self.workspace = WorkspaceService()

    async def run(
        self,
        project_id: str,
        user_request: str,
        approved_plan: ArchitecturePlan,
        on_status: StatusCallback | None = None,
        initial_folder_name: str = "",
    ) -> tuple[list[AgentOutput], str]:
        """
        Run the pipeline from Stage 4 onward (decomposition and user approval already done).
        Returns (outputs, final_folder_name) — folder_name may differ from initial if Kurai renamed it.
        """

        async def notify(msg: str) -> None:
            if on_status:
                await on_status(project_id, msg)

        await self.project_repo.update_status(project_id, "running")
        pipeline_trace_id = str(uuid.uuid4())

        # Stage 4: Kurai silent gate
        tracker.set_stage(project_id, "kurai_review")
        tracker.agent_started(project_id, "kurai", "CTO", "reviewing architecture")
        await notify("🔍 Kurai is reviewing the architecture...")
        try:
            decision = await self.kurai_gate.evaluate(project_id, approved_plan)
            self.kurai_gate.enforce(decision)
            tracker.agent_done(project_id, "kurai")
        except PipelineAbortedException as e:
            tracker.agent_failed(project_id, "kurai", e.reason)
            await self.project_repo.update_status(project_id, "failed")
            await notify(f"❌ Kurai rejected the architecture:\n\n{e.reason}")
            raise

        strategy = decision.implementation_strategy

        # Resolve final folder name: Kurai's suggestion takes priority if valid
        kurai_folder = (strategy.folder_name or "").strip().lower()
        import re as _re
        kurai_folder = _re.sub(r"[^a-z0-9_]", "_", kurai_folder)[:20].strip("_")
        final_folder_name = kurai_folder if kurai_folder else initial_folder_name

        # Rename scaffold dir NOW (before agents start writing) so agents and scaffold use the same path
        if final_folder_name and final_folder_name != initial_folder_name:
            import os as _os
            old_scaffold = self.workspace.project_dir(initial_folder_name)
            new_scaffold = self.workspace.project_dir(final_folder_name)
            if old_scaffold.exists() and not new_scaffold.exists():
                _os.rename(str(old_scaffold), str(new_scaffold))
            elif new_scaffold.exists():
                # Target folder already exists (from a previous project) — keep the freshly
                # scaffolded directory under its original name to avoid writing into the wrong project
                final_folder_name = initial_folder_name

        strategy_summary = (
            f"📁 Folder: `{final_folder_name}`\n"
            f"📋 Strategy: {strategy.state_management} state management"
            + (f" ({strategy.state_management_reason})" if strategy.state_management_reason else "")
        )
        if strategy.recommended_packages:
            strategy_summary += "\n📦 Packages: " + ", ".join(strategy.recommended_packages[:5])
        if strategy.key_decisions:
            strategy_summary += "\n🔑 " + "\n🔑 ".join(strategy.key_decisions[:3])

        if decision.decision == Decision.CONDITIONAL:
            await notify(
                f"⚠️ Kurai approved with conditions:\n\n"
                + "\n".join(f"• {c}" for c in decision.conditions)
                + f"\n\n{strategy_summary}\n\nProceeding with execution..."
            )
        else:
            await notify(f"✅ Kurai approved.\n\n{strategy_summary}\n\nStarting execution...")

        # Stage 5: Parallel execution
        plan_ref = AgentOutputReference(
            run_id=str(uuid.uuid4()),
            source_agent="akira",
            output_type="architecture",
            payload=approved_plan.model_dump(),
        )

        strategy_ctx = decision.implementation_strategy.model_dump() if decision.implementation_strategy else {}

        project_dir = self.workspace.project_dir(final_folder_name or initial_folder_name)
        project_dir_str = str(project_dir)

        def make_input(agent: str, instruction: str) -> AgentInput:
            return AgentInput(
                project_id=project_id,
                task_id=str(uuid.uuid4()),
                target_agent=agent,
                instruction=instruction,
                context={
                    "architecture_plan": approved_plan.model_dump(),
                    "implementation_strategy": strategy_ctx,
                    "project_dir": project_dir_str,
                },
                prior_outputs=[plan_ref],
                trace_id=pipeline_trace_id,
            )

        tracker.set_stage(project_id, "executing")

        # Select only the agents relevant to the requested tech stack
        agent_tasks: list[tuple] = []
        ts_lower = " ".join(approved_plan.tech_stack).lower()
        _cli_keywords = ("terminal", "cli", "command line", "console", "script", "cmd")
        is_cli = any(k in ts_lower for k in _cli_keywords)
        # Also treat pure Python with no web/mobile/frontend framework as CLI
        _web_keywords = ("fastapi", "flask", "django", "react", "flutter", "angular", "vue", "web", "rest", "http", "api")
        if "python" in ts_lower and not any(k in ts_lower for k in _web_keywords):
            is_cli = True

        if approved_plan.needs_backend():
            agent_tasks.append(("ryo", RyoAgent, "Backend", "writing Python FastAPI backend",
                                 "Generate the Python FastAPI backend code for this project."))
        if approved_plan.needs_frontend():
            ts = ts_lower
            if "flutter" in ts and "react" not in ts:
                instruction = "Generate the Flutter mobile application code for this project."
            elif "react" in ts and "flutter" not in ts:
                instruction = "Generate the React/TypeScript frontend code for this project."
            else:
                instruction = "Generate the React/TypeScript frontend and Flutter mobile code for this project."
            agent_tasks.append(("hana", HanaAgent, "Frontend", "writing frontend/mobile", instruction))
        # Skip Ren for CLI apps — no database needed regardless of what Akira planned
        if approved_plan.needs_database() and not is_cli:
            agent_tasks.append(("ren", RenAgent, "Database", "writing MySQL schema",
                                 "Generate all MySQL schema and migration files for this project."))
        is_flutter_only = "flutter" in ts_lower and not approved_plan.needs_backend()

        # Sora: skip for CLI projects and Flutter-only apps (no backend = no Docker needed)
        if not is_cli and not is_flutter_only:
            stack_hint = ", ".join(approved_plan.tech_stack)
            agent_tasks.append(("sora", SoraAgent, "DevOps", "writing Docker + CI/CD",
                                 f"Tech stack: {stack_hint}. Generate Docker and CI/CD configuration files for this project."))

        # Yuki: skip for Flutter-only apps and CLI projects — no UI to design
        if not is_flutter_only and not is_cli:
            agent_tasks.append(("yuki", YukiAgent, "Design", "writing UI specs",
                                 "Generate UI component specifications and design tokens for this project."))

        active_names = [t[0] for t in agent_tasks]
        for name, _, role, task, _ in agent_tasks:
            tracker.agent_started(project_id, name, role, task)
        await notify(f"⚙️ Executing: {', '.join(n.capitalize() for n in active_names)} working in parallel...")

        results = await asyncio.gather(*[
            _run_agent_isolated(agent_cls, make_input(name, instruction))
            for name, agent_cls, _, _, instruction in agent_tasks
        ], return_exceptions=True)

        # Separate successes from failures — report per-agent errors
        exec_outputs: list[AgentOutput] = []
        failed_agents: list[tuple[str, str]] = []
        for (name, _, _, _, _), result in zip(agent_tasks, results):
            if isinstance(result, Exception):
                tracker.agent_failed(project_id, name, str(result)[:80])
                failed_agents.append((name, str(result)))
            else:
                tracker.agent_done(project_id, name)
                exec_outputs.append(result)

        # Ren failure is non-blocking — schema is often embedded in backend migration code
        NON_BLOCKING = {"ren"}
        blocking_failures = [(n, e) for n, e in failed_agents if n not in NON_BLOCKING]
        non_blocking_failures = [(n, e) for n, e in failed_agents if n in NON_BLOCKING]
        if non_blocking_failures:
            warn_text = "\n".join(f"• {n}: {e[:120]}" for n, e in non_blocking_failures)
            await notify(f"⚠️ Non-blocking agent failure (continuing):\n{warn_text}")
        if blocking_failures:
            fail_summary = "\n".join(f"• {n}: {e[:120]}" for n, e in blocking_failures)
            await self.project_repo.update_status(project_id, "failed")
            await notify(f"❌ {len(blocking_failures)} agent(s) failed:\n{fail_summary}")
            raise RuntimeError(f"Agent(s) failed: {', '.join(n for n, _ in blocking_failures)}")

        # Stage 5b: Riku code review — catch structural issues before security + QA
        tracker.set_stage(project_id, "code_review")
        tracker.agent_started(project_id, "riku", "Code Review", "reviewing generated code")
        await notify("🔎 Riku is reviewing the generated code...")
        riku_input = AgentInput(
            project_id=project_id,
            task_id=str(uuid.uuid4()),
            target_agent="riku",
            instruction=(
                f"Review all generated code for correctness, structure, and requirement compliance. "
                f"Tech stack: {', '.join(approved_plan.tech_stack)}."
            ),
            context={
                "project_dir": project_dir_str,
                "architecture_plan": approved_plan.model_dump(),
                "user_request": user_request,
            },
            trace_id=pipeline_trace_id,
        )
        try:
            riku_output = await self.riku.execute(riku_input)
            tracker.agent_done(project_id, "riku")
            from contracts.review_report import ReviewReport
            review = ReviewReport.model_validate(riku_output.payload)
            critical_issues = [i for i in review.issues if i.problem]
            if critical_issues and len(critical_issues) >= 3:
                await notify(
                    f"⚠️ Riku found {len(critical_issues)} structural issue(s) — Kiro is pre-fixing before QA..."
                )
                tracker.agent_started(project_id, "kiro", "Debugger", "pre-fixing Riku issues")
                riku_fix_instruction = (
                    "Fix the following structural issues found by the code reviewer before QA:\n\n"
                    + "\n".join(
                        f"- {i.title}: {i.problem} → {i.better_approach}"
                        for i in critical_issues[:8]
                    )
                )
                kiro_preflight = AgentInput(
                    project_id=project_id,
                    task_id=str(uuid.uuid4()),
                    target_agent="kiro",
                    instruction=riku_fix_instruction,
                    context={"project_dir": project_dir_str, "riku_issues": [i.model_dump() for i in critical_issues]},
                    trace_id=pipeline_trace_id,
                )
                kiro_preflight_output = await self.kiro.execute(kiro_preflight)
                tracker.agent_done(project_id, "kiro")
                exec_outputs.append(kiro_preflight_output)
            else:
                await notify(
                    f"✅ Riku review passed"
                    + (f" ({len(critical_issues)} minor note(s))." if critical_issues else ".")
                )
        except Exception as e:
            tracker.agent_failed(project_id, "riku", str(e)[:80])
            await notify("⚠️ Riku review skipped (non-blocking): " + str(e)[:100])

        # Stage 6: Security gate
        tracker.set_stage(project_id, "security")
        tracker.agent_started(project_id, "shin", "Security", "scanning for vulnerabilities")
        await notify("🛡️ Shin is scanning for security vulnerabilities...")
        shin_input = AgentInput(
            project_id=project_id,
            task_id=str(uuid.uuid4()),
            target_agent="shin",
            instruction=(
                f"Perform static security analysis. Tech stack: {', '.join(approved_plan.tech_stack)}. "
                "Only flag REAL vulnerabilities present in the actual code — no hypothetical issues."
            ),
            context={"project_dir": project_dir_str, "tech_stack": approved_plan.tech_stack},
            trace_id=pipeline_trace_id,
        )
        shin_output = await self.shin.execute(shin_input)
        security_report = SecurityReport.model_validate(shin_output.payload)
        await self.shin_gate.persist_findings(project_id, shin_output.run_id, security_report)

        try:
            self.shin_gate.enforce(security_report)
            tracker.agent_done(project_id, "shin")
        except SecurityGateException as e:
            tracker.agent_failed(project_id, "shin", "critical/high findings blocked pipeline")
            await self.project_repo.update_status(project_id, "failed")
            findings_text = "\n".join(
                f"• [{f.severity.upper()}] {f.category}: {f.description}"
                for f in e.findings
            )
            await notify(f"🚨 Shin blocked the pipeline:\n\n{findings_text}\n\nKiro will fix these in the next iteration.")
            raise

        if security_report.findings:
            await notify(
                f"⚠️ Shin found {len(security_report.findings)} medium/low issue(s) — logged, not blocking."
            )
        else:
            await notify("✅ Shin found no security issues.")

        # Stage 7: QA iteration loop
        tracker.set_stage(project_id, "qa")
        current_outputs = list(exec_outputs)

        for iteration in range(self.iteration_controller.max_iterations):
            tracker.agent_started(project_id, "yosu", "QA", f"QA pass {iteration + 1}")
            await notify(f"🧪 Yosu running QA (iteration {iteration + 1})...")

            yosu_input = AgentInput(
                project_id=project_id,
                task_id=str(uuid.uuid4()),
                target_agent="yosu",
                instruction="Review all project code files for quality, completeness, and correctness.",
                context={"project_dir": project_dir_str},
                iteration_number=iteration,
                trace_id=pipeline_trace_id,
            )
            yosu_output = await self.yosu.execute(yosu_input)
            qa_report = QaReport.model_validate(yosu_output.payload)

            if qa_report.all_passed:
                tracker.agent_done(project_id, "yosu")
                await notify("✅ Yosu QA passed. Pipeline complete!")
                break

            # Filter out issues that reference file paths not on disk (hallucinations)
            real_issues = _filter_real_issues(qa_report.issues, Path(project_dir_str))
            if not real_issues:
                tracker.agent_done(project_id, "yosu")
                await notify("✅ Yosu QA: all reported issues reference non-existent files (filtered). Pipeline complete!")
                break

            tracker.agent_done(project_id, "yosu")
            issues_text = "\n".join(f"• {i}" for i in real_issues)
            await notify(f"⚠️ QA found issues (iteration {iteration + 1}):\n{issues_text}\n\nKiro is fixing...")
            tracker.agent_started(project_id, "kiro", "Debugger", f"fixing QA issues (pass {iteration + 1})")

            kiro_instruction = self.iteration_controller.build_kiro_instruction(qa_report, real_issues)

            kiro_input = AgentInput(
                project_id=project_id,
                task_id=str(uuid.uuid4()),
                target_agent="kiro",
                instruction=kiro_instruction,
                context={"project_dir": project_dir_str, "qa_issues": real_issues},
                iteration_number=iteration,
                trace_id=pipeline_trace_id,
            )
            kiro_output = await self.kiro.execute(kiro_input)
            tracker.agent_done(project_id, "kiro")
            current_outputs.append(kiro_output)

            should_continue = await self.iteration_controller.should_continue(project_id, qa_report)
            if not should_continue:
                await notify(
                    f"⚠️ Max QA iterations ({self.iteration_controller.max_iterations}) reached. "
                    "Escalating to Akira for architecture redesign..."
                )
                # Escalation: Akira redesigns based on recurring QA failures
                try:
                    tracker.agent_started(project_id, "akira", "Architect", "redesigning after QA failures")
                    escalation_context = {
                        "original_plan": approved_plan.model_dump(),
                        "user_request": user_request,
                        "qa_failures": qa_report.issues[:10],
                        "iteration_count": self.iteration_controller.max_iterations,
                    }
                    akira_escalation_input = AgentInput(
                        project_id=project_id,
                        task_id=str(uuid.uuid4()),
                        target_agent="akira",
                        instruction=(
                            f"The pipeline has exhausted {self.iteration_controller.max_iterations} QA iterations "
                            f"without passing. Recurring issues: {'; '.join(qa_report.issues[:5])}. "
                            "Revise the architecture to address these failures. "
                            "Keep the same tech stack but restructure the approach."
                        ),
                        context=escalation_context,
                        trace_id=pipeline_trace_id,
                    )
                    akira_esc_output = await self.akira.execute(akira_escalation_input)
                    tracker.agent_done(project_id, "akira")
                    await notify("✅ Akira has produced a revised architecture. Delivering best available output.")
                    # Append the revised plan as an additional output
                    current_outputs.append(akira_esc_output)
                except Exception as esc_err:
                    tracker.agent_failed(project_id, "akira", str(esc_err)[:80])
                    await notify("⚠️ Akira escalation failed. Delivering best available output.")
                break

        await self.project_repo.update_status(project_id, "completed")
        tracker.finish_project(project_id)

        # Background: extract lessons from this project into the knowledge base
        outputs_summary = "\n".join(
            f"[{o.agent}] {o.output_type}: {str(o.payload)[:300]}"
            for o in current_outputs
        )
        asyncio.create_task(_learn_from_project(
            project_id=project_id,
            project_name=approved_plan.project_name,
            tech_stack=approved_plan.tech_stack,
            outputs_summary=outputs_summary,
            ollama=OllamaClient(),
        ))

        return current_outputs, final_folder_name

    async def decompose_and_plan(
        self,
        project_id: str,
        user_request: str,
    ) -> tuple[TaskDecomposition, ArchitecturePlan]:
        """Stage 1 + 2: Yoru decomposes, Akira plans. Returns both for user review."""

        # Stage 1: Yoru decomposes
        yoru_input = AgentInput(
            project_id=project_id,
            task_id=str(uuid.uuid4()),
            target_agent="yoru",
            instruction=user_request,
        )
        yoru_output = await self.yoru.execute(yoru_input)
        decomposition = TaskDecomposition.model_validate(yoru_output.payload)

        # Stage 2: Akira plans — provide existing workspace context
        existing_projects = self.workspace.list_projects()
        workspace_context = {"existing_projects_in_workspace": existing_projects[:10]}

        akira_input = AgentInput(
            project_id=project_id,
            task_id=str(uuid.uuid4()),
            target_agent="akira",
            instruction=f"Create a detailed architecture plan for: {decomposition.project_description}",
            context={"decomposition": decomposition.model_dump(), "workspace": workspace_context},
            prior_outputs=[AgentOutputReference(
                run_id=yoru_output.run_id,
                source_agent="yoru",
                output_type="architecture",
                payload=yoru_output.payload,
            )],
        )
        akira_output = await self.akira.execute(akira_input)
        plan = ArchitecturePlan.model_validate(akira_output.payload)

        return decomposition, plan
