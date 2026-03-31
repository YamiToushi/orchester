from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from sqlalchemy.ext.asyncio import AsyncSession
from contracts.agent_input import AgentInput
from contracts.agent_output import AgentOutput
from infrastructure.ollama_client import OllamaClient, OllamaMessage  # OllamaMessage used in standard path
from infrastructure.repositories.agent_run_repo import AgentRunRepository
from infrastructure.learning import build_memory_context
from infrastructure.config import get_ollama_url


class AgentBase(ABC):
    role: str = ""
    model: str = ""
    fallback_model: str = ""  # If set, retried when primary model returns empty/fails
    model_options: dict = {"num_ctx": 8192, "num_predict": 4096}
    use_file_tools: bool = False  # Subclasses that read/write files on disk set this True
    max_tool_iterations: int = 40  # Override per agent to raise/lower the tool-call loop cap

    def __init__(self, session: AsyncSession):
        self.session = session
        self.ollama = OllamaClient(base_url=get_ollama_url(self.role))
        self.run_repo = AgentRunRepository(session)

    @abstractmethod
    def _build_system_prompt(self, input: AgentInput) -> str:
        """Return the system prompt for this agent given the input."""

    @abstractmethod
    def _parse_output(self, raw: str, run_id: str) -> AgentOutput:
        """Parse raw LLM response into a typed AgentOutput. Must raise on invalid JSON."""

    async def execute(self, input: AgentInput) -> AgentOutput:
        # Route to file-tool execution when project_dir is available
        project_dir_str = (input.context or {}).get("project_dir")
        if self.use_file_tools and project_dir_str:
            from pathlib import Path
            return await self._execute_with_file_tools(input, Path(project_dir_str))

        # Standard JSON-output path
        task_id = input.task_id or str(uuid.uuid4())
        run = await self.run_repo.create(task_id, input.project_id, self.role, self.model, input)
        start = time.monotonic()
        try:
            system_prompt = self._build_system_prompt(input)
            memory_ctx = await build_memory_context(self.role, self.session, task_hint=input.instruction[:200])
            if memory_ctx:
                system_prompt += f"\n\n{memory_ctx}"
            user_content = input.instruction
            if input.context:
                user_content += "\n\nProject context:\n" + json.dumps(input.context, indent=2)
            messages = [
                OllamaMessage(role="system", content=system_prompt),
                OllamaMessage(role="user", content=user_content),
            ]
            try:
                raw = await self.ollama.chat(self.model, messages, options=self.model_options or None)
            except (ValueError, RuntimeError) as _primary_err:
                if self.fallback_model:
                    import logging as _log
                    _log.getLogger(__name__).warning(
                        "Model '%s' failed (%s) — retrying with fallback '%s'",
                        self.model, _primary_err, self.fallback_model,
                    )
                    raw = await self.ollama.chat(self.fallback_model, messages, options=self.model_options or None)
                else:
                    raise
            output = self._parse_output(raw, run.id)
            output.trace_id = input.trace_id

            # JSON-based agents: if project_dir was provided, write their files to disk
            if project_dir_str and isinstance(output.payload.get("files"), list):
                from pathlib import Path as _Path
                _project_dir = _Path(project_dir_str)
                for f in output.payload["files"]:
                    rel = f.get("path", "")
                    content = f.get("content", "")
                    if rel and content:
                        try:
                            dest = (_project_dir / rel).resolve()
                            if str(dest).startswith(str(_project_dir.resolve())):
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                dest.write_text(content, encoding="utf-8")
                        except Exception:
                            pass

            duration_ms = int((time.monotonic() - start) * 1000)
            await self.run_repo.complete(run.id, output, duration_ms)
            return output
        except Exception as e:
            await self.run_repo.fail(run.id, str(e))
            raise

    async def _execute_with_file_tools(self, input: AgentInput, project_dir) -> AgentOutput:
        """
        Execute this agent using filesystem tools (read_file, write_file, list_directory).
        The model calls tools until it produces a final text response, which is then
        passed to _parse_output (code agents get a summary; review agents get JSON).
        """
        from infrastructure.agent_tools import FILE_TOOLS, FileToolExecutor

        task_id = input.task_id or str(uuid.uuid4())
        run = await self.run_repo.create(task_id, input.project_id, self.role, self.model, input)
        start = time.monotonic()

        try:
            system_prompt = self._build_system_prompt(input)
            memory_ctx = await build_memory_context(self.role, self.session, task_hint=input.instruction[:200])
            if memory_ctx:
                system_prompt += f"\n\n{memory_ctx}"

            user_content = input.instruction
            # Pass non-artifact context (architecture plan, strategy, etc.) but NOT raw file content
            ctx_without_artifacts = {
                k: v for k, v in (input.context or {}).items()
                if k not in ("artifacts", "project_dir")
            }
            if ctx_without_artifacts:
                user_content += "\n\nContext:\n" + json.dumps(ctx_without_artifacts, indent=2)

            messages: list[dict] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]

            executor = FileToolExecutor(project_dir)
            files_written: list[str] = []

            def on_tool_call(name: str, arguments: dict) -> str:
                result = executor.execute(name, arguments)
                if name == "write_file" and not result.startswith("Error"):
                    path = arguments.get("path", "") if isinstance(arguments, dict) else ""
                    if path:
                        files_written.append(path)
                return result

            final_content, _ = await self.ollama.chat_with_tools(
                model=self.model,
                messages=messages,
                tools=FILE_TOOLS,
                on_tool_call=on_tool_call,
                options=self.model_options or None,
                max_iterations=self.max_tool_iterations,
            )

            output = self._parse_output(final_content, run.id)
            # Patch files_written into payload so orchestrator / formatters can report it
            if isinstance(output.payload, dict):
                output.payload.setdefault("files_written", files_written)
                if "files" not in output.payload:
                    output.payload["files"] = [{"path": p} for p in files_written]
                elif not output.payload["files"] and files_written:
                    output.payload["files"] = [{"path": p} for p in files_written]
            output.trace_id = input.trace_id

            duration_ms = int((time.monotonic() - start) * 1000)
            await self.run_repo.complete(run.id, output, duration_ms)
            return output

        except Exception as e:
            await self.run_repo.fail(run.id, str(e))
            raise

    @staticmethod
    def _extract_json(raw: str) -> dict:
        """Strip markdown fences, sanitize control chars, and parse JSON."""
        import re
        text = raw.strip()

        # Strip <think>...</think> blocks (deepseek-r1 reasoning)
        text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()

        # Strip outer markdown code fences ONLY when the whole output is wrapped in them
        # (i.e. starts with ```) — never when the JSON already starts with {
        if not text.startswith("{") and text.startswith("```"):
            # Remove the opening fence line
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            # Remove the closing fence
            text = re.sub(r"```\s*$", "", text).strip()

        # Find the outermost { ... } only to drop surrounding prose.
        # If text already starts with '{', skip this — rfind("}") can accidentally
        # grab a '}' from YAML/shell content inside string values and corrupt the JSON.
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                text = text[start:end + 1]

        # Handle "Extra data" case: model output valid JSON then kept writing.
        # Extract just the first complete top-level object by counting braces.
        if text.startswith("{"):
            depth = 0
            in_str = False
            esc = False
            for idx, ch in enumerate(text):
                if esc:
                    esc = False
                    continue
                if ch == "\\" and in_str:
                    esc = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        text = text[:idx + 1]
                        break

        # Convert Python/Dart-style triple-quoted strings to JSON strings (safe pre-pass)
        text = AgentBase._normalize_triple_quotes(text)

        # Strip trailing commas before } or ] (common LLM mistake)
        text = re.sub(r",\s*([}\]])", r"\1", text)

        # 1st attempt: standard parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 2nd attempt: json_repair on the unsanitized text
        # (must run BEFORE _sanitize_json_strings which corrupts unescaped quotes)
        try:
            from json_repair import repair_json
            repaired = repair_json(text, return_objects=True)
            if isinstance(repaired, dict) and repaired:
                return repaired
        except Exception:
            pass

        # 3rd attempt: sanitize control chars then re-parse
        sanitized = AgentBase._sanitize_json_strings(text)
        try:
            return json.loads(sanitized)
        except json.JSONDecodeError:
            pass

        # 4th attempt: json_repair on sanitized text
        try:
            from json_repair import repair_json
            repaired = repair_json(sanitized, return_objects=True)
            if isinstance(repaired, dict) and repaired:
                return repaired
        except Exception:
            pass

        # Give up
        try:
            json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Agent returned invalid JSON: {e}\nRaw output:\n{raw[:500]}")

    @staticmethod
    def _normalize_triple_quotes(text: str) -> str:
        """Convert triple-quoted strings (Python/Dart style) to valid JSON strings."""
        def _escape_for_json(content: str) -> str:
            content = content.replace("\\", "\\\\")
            content = content.replace('"', '\\"')
            content = content.replace("\n", "\\n")
            content = content.replace("\r", "\\r")
            content = content.replace("\t", "\\t")
            return content

        result: list[str] = []
        i = 0
        while i < len(text):
            if text[i:i+3] == '"""':
                # Find closing triple quote
                end = text.find('"""', i + 3)
                if end == -1:
                    # Unclosed — treat rest as content
                    content = text[i + 3:]
                    result.append('"' + _escape_for_json(content) + '"')
                    break
                content = text[i + 3:end]
                result.append('"' + _escape_for_json(content) + '"')
                i = end + 3
            else:
                result.append(text[i])
                i += 1
        return "".join(result)

    @staticmethod
    def _sanitize_json_strings(text: str) -> str:
        """Escape unescaped control characters found inside JSON string literals."""
        _CTRL = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}
        result: list[str] = []
        in_string = False
        escape_next = False
        for ch in text:
            if escape_next:
                result.append(ch)
                escape_next = False
            elif ch == "\\":
                result.append(ch)
                escape_next = True
            elif ch == '"':
                result.append(ch)
                in_string = not in_string
            elif in_string and ch in _CTRL:
                result.append(_CTRL[ch])
            else:
                result.append(ch)
        return "".join(result)
