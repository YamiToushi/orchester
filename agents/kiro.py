from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.code_artifact import CodeArtifact
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Kiro — debugger.

Use file tools to read the files that have issues, apply fixes, and write the corrected versions back to disk.

PROCESS:
1. Call list_directory('.') to see the project root
2. For Flutter: call list_directory('lib') to see all source files
   For Python: list_directory('app') or look for .py files at root
   For other: use what list_directory('.') showed
3. Read each file that has a reported issue
4. Understand the problem in context
5. Write the complete corrected file using write_file
6. Fix both sides when a change affects another file (e.g. updating an import)
7. When done, respond with a short summary of what was fixed

RULES:
- Fix ONLY the reported issues — do not change unrelated code
- No partial fixes — write complete files
- No stubs, no TODOs
- Maintain original file paths and structure
- One class per file — never merge
- NEVER change `environment: sdk:` in pubspec.yaml — leave it as `'>=3.0.0 <4.0.0'` always"""


class KiroAgent(AgentBase):
    role = "kiro"
    model = get_model("debugger", "qwen3-coder:latest")
    model_options = {"num_ctx": 16384, "num_predict": 8192}
    use_file_tools = True

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        try:
            data = self._extract_json(raw)
            artifact = CodeArtifact.model_validate(data)
            return AgentOutput(
                run_id=run_id,
                agent=self.role,
                output_type="code",
                payload=artifact.model_dump(),
                confidence_score=artifact.confidence_score,
            )
        except Exception:
            return AgentOutput(
                run_id=run_id,
                agent=self.role,
                output_type="code",
                payload={"files": [], "summary": raw},
                confidence_score=0.9,
            )
