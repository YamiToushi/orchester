from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Tool schema — passed to Ollama's tool-calling API
# ---------------------------------------------------------------------------

FILE_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a file from the project directory. "
                "Always read a file before overwriting it so you understand the existing content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the project root, e.g. 'lib/main.dart' or 'pubspec.yaml'.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write complete content to a file. "
                "Creates the file (and any parent directories) if it does not exist; "
                "overwrites it if it does. Always write the full file — never a partial diff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the project root.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete file content to write.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List the files and folders inside a directory of the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to the project root. Use '.' for the project root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Executor — runs tool calls within a bounded project directory
# ---------------------------------------------------------------------------

class FileToolExecutor:
    """Executes file tool calls, keeping all access within project_dir."""

    def __init__(self, project_dir: Path):
        self.project_dir = project_dir.resolve()

    def execute(self, name: str, arguments: dict | str) -> str:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except Exception:
                return f"Error: could not parse tool arguments: {arguments!r}"

        if name == "read_file":
            return self._read_file(arguments.get("path", ""))
        if name == "write_file":
            return self._write_file(
                arguments.get("path", ""),
                arguments.get("content", ""),
            )
        if name == "list_directory":
            return self._list_directory(arguments.get("path", "."))
        return f"Unknown tool: {name}"

    # ------------------------------------------------------------------

    def _safe_path(self, relative: str) -> Path | None:
        """Resolve path and ensure it stays inside project_dir."""
        try:
            full = (self.project_dir / relative).resolve()
            # Use is_relative_to to avoid false matches on sibling dirs
            # (e.g. /work/foo would incorrectly pass startswith check for /work/foobar)
            if not full.is_relative_to(self.project_dir):
                return None
            return full
        except Exception:
            return None

    def _read_file(self, path: str) -> str:
        full = self._safe_path(path)
        if full is None:
            return "Error: path is outside the project directory"
        if not full.exists():
            return f"File not found: {path}"
        try:
            return full.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return f"Error reading {path}: {exc}"

    def _write_file(self, path: str, content: str) -> str:
        full = self._safe_path(path)
        if full is None:
            return "Error: path is outside the project directory"
        try:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
            return f"OK: wrote {path} ({len(content)} chars)"
        except Exception as exc:
            return f"Error writing {path}: {exc}"

    def _list_directory(self, path: str) -> str:
        full = self._safe_path(path)
        if full is None:
            return "Error: path is outside the project directory"
        if not full.exists():
            return f"Directory not found: {path}"
        try:
            lines: list[str] = []
            self._collect_tree(full, path, lines, depth=0, max_depth=2)
            return "\n".join(lines) if lines else "(empty)"
        except Exception as exc:
            return f"Error listing {path}: {exc}"

    def _collect_tree(self, directory: Path, rel_prefix: str, lines: list[str], depth: int, max_depth: int) -> None:
        """Recursively collect directory entries up to max_depth levels."""
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name))
        except Exception:
            return
        for e in entries:
            rel = f"{rel_prefix}/{e.name}" if rel_prefix != "." else e.name
            if e.is_dir():
                lines.append(f"dir  {rel}/")
                if depth < max_depth:
                    self._collect_tree(e, rel, lines, depth + 1, max_depth)
            else:
                lines.append(f"file {rel}")
