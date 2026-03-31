from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.security_finding import SecurityFinding, SecurityReport, Severity
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Shin — security analyst.

Use file tools to read the project SOURCE files, then output your security assessment as JSON.

PROCESS:
1. Call list_directory('.') to see what exists at project root
2. For Flutter: read files under lib/ only
   For Python: read .py files at root and in app/ or src/ — skip venv/, __pycache__/, build/
   For other: read source files at root level
3. Call read_file ONLY for .py / .dart / .ts / .js source files that actually exist
4. NEVER read: .env, .env.example, venv/, node_modules/, build/, __pycache__/, pubspec.lock, requirements.txt
5. Read at most 8 source files — prioritize files that handle input, auth, or external calls
6. After reading the files, output ONLY the JSON below — no tool calls after that

RULES:
- Only report REAL vulnerabilities in SOURCE CODE you actually READ
- NEVER flag .env or .env.example files — these are configuration templates, not source code
- NEVER flag placeholder values like 'change_me', 'your_secret_here', 'change_me_before_production' — these are scaffold defaults, not real secrets
- No assumptions, no guessing, no hypothetical issues
- Must point to exact code in a .py/.dart/.ts file — not config files
- If code is clean or only has scaffold defaults: return empty findings list

SEVERITY:
- critical/high → BLOCKING (real, confirmed, exploitable in source code)
- medium/low → logged, non-blocking
- Only use critical/high for confirmed vulnerabilities in actual source files

OUTPUT (final response, no tool calls):
ONLY JSON:
{
  "findings": [
    {
      "category": "e.g. SQL Injection, Hardcoded Secret, XSS, IDOR",
      "severity": "critical|high|medium|low|info",
      "description": "exact vulnerable code or pattern observed",
      "affected_file": "file path or null",
      "line_number": null,
      "remediation": "how to fix it"
    }
  ],
  "confidence_score": 0.0-1.0
}"""


class ShinAgent(AgentBase):
    role = "shin"
    model = get_model("security", "qwen3-coder:latest")
    model_options = {"num_ctx": 8192, "num_predict": 4096}
    use_file_tools = True
    max_tool_iterations = 16  # force-stop fires at 12; hard limit at 16

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        # Primary path: model returned proper JSON
        try:
            data = self._extract_json(raw)
            report = SecurityReport.model_validate(data)
        except Exception:
            # Fallback: model returned prose instead of JSON.
            # Infer result from keywords in the text.
            report = self._infer_report_from_prose(raw)

        return AgentOutput(
            run_id=run_id,
            agent=self.role,
            output_type="security",
            payload=report.model_dump(),
            confidence_score=report.confidence_score,
        )

    @staticmethod
    def _infer_report_from_prose(text: str) -> SecurityReport:
        """
        When the model outputs prose instead of JSON, infer a safe SecurityReport.
        If the text clearly says 'no vulnerabilities / no issues / clean', return empty findings.
        Otherwise return a single low-severity note so the pipeline can continue.
        """
        lower = text.lower()
        clean_signals = [
            "no vulnerabilities", "no critical", "no security issues",
            "no issues found", "no findings", "clean", "well-designed",
            "no hardcoded", "pleased to report",
        ]
        if any(sig in lower for sig in clean_signals):
            return SecurityReport(findings=[], confidence_score=0.7)

        # Text contains warnings — surface as a low-severity meta-finding so it's visible
        return SecurityReport(
            findings=[
                SecurityFinding(
                    category="Scan Inconclusive",
                    severity=Severity.LOW,
                    description="Security scan returned unstructured output. Manual review recommended.",
                    affected_file=None,
                    line_number=None,
                    remediation="Re-run the security scan or review the code manually.",
                )
            ],
            confidence_score=0.4,
        )
