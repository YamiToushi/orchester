from __future__ import annotations
from pydantic import BaseModel, field_validator, model_validator
import os


class CodeFile(BaseModel):
    path: str
    content: str
    language: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: dict) -> dict:
        if not isinstance(data, dict):
            return data
        # Handle capital-P 'Path', 'Content', 'Language'
        normalized = {k.lower(): v for k, v in data.items()}
        # Infer language from file extension if missing
        if not normalized.get("language") and normalized.get("path"):
            ext = os.path.splitext(normalized["path"])[1].lstrip(".")
            normalized["language"] = {
                "dart": "dart", "cs": "csharp", "ts": "typescript",
                "tsx": "typescript", "js": "javascript", "jsx": "javascript",
                "py": "python", "sql": "sql", "yml": "yaml", "yaml": "yaml",
                "json": "json", "md": "markdown", "sh": "shell",
                "dockerfile": "dockerfile",
            }.get(ext, ext or "text")
        return normalized


class CodeArtifact(BaseModel):
    agent: str
    description: str = ""
    files: list[CodeFile] = []
    notes: list[str] = []
    confidence_score: float = 0.8

    @field_validator("files", mode="before")
    @classmethod
    def _filter_files(cls, v: list) -> list:
        """Drop any non-dict items (e.g. 'notes', ['suggestions']) that models
        accidentally put inside the files array."""
        if not isinstance(v, list):
            return []
        return [item for item in v if isinstance(item, dict) and ("path" in item or "Path" in item)]
