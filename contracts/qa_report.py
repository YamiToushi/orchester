from __future__ import annotations
from pydantic import BaseModel, computed_field, field_validator


class TestResult(BaseModel):
    name: str
    passed: bool
    message: str | None = None


class QaReport(BaseModel):
    test_results: list[TestResult]
    issues: list[str] = []
    suggestions: list[str] = []
    confidence_score: float = 0.8

    @field_validator("test_results", mode="before")
    @classmethod
    def _coerce_test_results(cls, v):
        """qwen3 sometimes returns test_results as a dict keyed by file path.
        Flatten any such structure into a list of TestResult-compatible dicts."""
        if isinstance(v, dict):
            results = []
            for key, val in v.items():
                if isinstance(val, dict):
                    # e.g. {"lib/services/calculator_service.dart": {"testIsValidNumber": "..."}}
                    for test_name, detail in val.items():
                        passed = True
                        msg = str(detail) if detail else None
                        # Treat as failed if the detail contains failure keywords
                        if msg and any(k in msg.lower() for k in ("fail", "error", "invalid", "missing", "not")):
                            passed = False
                        results.append({"name": f"{key}: {test_name}", "passed": passed, "message": msg})
                else:
                    passed = True
                    msg = str(val) if val else None
                    if msg and any(k in msg.lower() for k in ("fail", "error", "invalid", "missing", "not")):
                        passed = False
                    results.append({"name": key, "passed": passed, "message": msg})
            return results
        if not isinstance(v, list):
            return []
        return v

    @field_validator("issues", "suggestions", mode="before")
    @classmethod
    def _coerce_to_strings(cls, v: list) -> list[str]:
        if not isinstance(v, list):
            return []
        return [item if isinstance(item, str) else str(item) for item in v]

    @computed_field
    @property
    def all_passed(self) -> bool:
        return all(t.passed for t in self.test_results) and not self.issues


class DebugReport(BaseModel):
    identified_issues: list[str]
    fixes_applied: list[str]
    remaining_issues: list[str] = []
    confidence_score: float = 0.8
