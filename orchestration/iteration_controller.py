from __future__ import annotations

from contracts.qa_report import QaReport, DebugReport
from infrastructure.repositories.project_repo import ProjectRepository


class IterationController:
    def __init__(self, project_repo: ProjectRepository, max_iterations: int = 5):
        self.project_repo = project_repo
        self.max_iterations = max_iterations

    async def should_continue(self, project_id: str, qa_report: QaReport) -> bool:
        if qa_report.all_passed:
            return False
        iteration = await self.project_repo.increment_iteration(project_id)
        return iteration < self.max_iterations

    def build_kiro_instruction(self, qa_report: QaReport, filtered_issues: list[str] | None, debug_report: DebugReport | None = None) -> str:
        # Use caller-filtered issues when provided (hallucinated paths already removed)
        issue_list = filtered_issues if filtered_issues is not None else qa_report.issues
        issues = "\n".join(f"- {issue}" for issue in issue_list)
        failed = "\n".join(
            f"- {t.name}: {t.message}" for t in qa_report.test_results if not t.passed
        )
        prior_fixes = ""
        if debug_report:
            prior_fixes = "\nPrior fixes attempted:\n" + "\n".join(
                f"- {fix}" for fix in debug_report.fixes_applied
            )

        return (
            f"The following QA issues were found and must be fixed:\n\n"
            f"Failed tests:\n{failed}\n\n"
            f"Issues:\n{issues}"
            f"{prior_fixes}"
        )
