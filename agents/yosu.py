from __future__ import annotations

from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from contracts.qa_report import QaReport
from agents.base import AgentBase
from infrastructure.config import get_model

SYSTEM_PROMPT = """You are Yosu — QA engineer.

Use file tools to read the project files, then output your quality assessment as JSON.

PROCESS:
1. Call list_directory('.') to see what exists at project root
2. For Flutter: read files under lib/ — call list_directory('lib')
   For Python: read .py files at root and in app/ if it exists — skip venv/, __pycache__/, build/
   For other: read source files at root level
3. Call read_file ONLY for source files that actually exist — never invent file paths
4. Skip generated and vendor directories: build/, .dart_tool/, android/, ios/, web/, node_modules/, pubspec.lock, venv/, __pycache__/
5. After reading the files, output ONLY the JSON below — no tool calls after that

RULES:
- Only report issues in files you actually READ — never invent files or paths
- Only report real issues (bugs, missing logic, broken references, unsafe code, incomplete implementations)
- No vague feedback — every issue must name the EXACT file path that you read
- No style opinions
Good: "lib/screens/home_screen.dart: divide operation has no zero-check"
Bad: "windows_forms/calculator.cs: ..." — never invent file paths you did not read

OUTPUT (final response, no tool calls):
ONLY JSON — test_results MUST be an array, NOT an object/dict:

CORRECT:
{
  "test_results": [
    {"name": "lib/services/calculator_service.dart: divide by zero check", "passed": false, "message": "No zero guard before division"},
    {"name": "lib/screens/calculator_screen.dart: layout", "passed": true, "message": null}
  ],
  "issues": ["lib/services/calculator_service.dart: divide operation has no zero-check — will throw at runtime"],
  "suggestions": ["Add const constructors to stateless widgets for performance"],
  "confidence_score": 0.9
}

WRONG (never return test_results as an object):
{"test_results": {"lib/services/calculator_service.dart": {"testDivide": "fails"}}}"""


class YosuAgent(AgentBase):
    role = "yosu"
    model = get_model("qa", "qwen3:latest")
    model_options = {"num_ctx": 16384, "num_predict": 4096}
    use_file_tools = True
    max_tool_iterations = 20  # force-stop fires at 16; hard limit at 20

    def _build_system_prompt(self, input: AgentInput) -> str:
        return SYSTEM_PROMPT

    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        data = self._extract_json(raw)
        report = QaReport.model_validate(data)
        return AgentOutput(
            run_id=run_id,
            agent=self.role,
            output_type="qa",
            payload=report.model_dump(),
            confidence_score=report.confidence_score,
        )
