from __future__ import annotations
from pydantic import BaseModel, field_validator


class ReviewIssue(BaseModel):
    title: str
    code_reference: str = ""
    problem: str
    better_approach: str = ""


class SummaryTable(BaseModel):
    logic_correctness: str = "Average"
    naming: str = "Average"
    project_structure: str = "Average"
    spec_compliance: str = "Average"
    edge_case_handling: str = "Average"
    code_cleanliness: str = "Average"


class ReviewReport(BaseModel):
    programmer_level: str
    level_reasoning: str = ""
    constraint_compliance: list[str] = []
    did_well: list[str] = []
    issues: list[ReviewIssue] = []
    edge_cases: list[str] = []
    code_style: str = ""
    summary_table: SummaryTable = SummaryTable()
    final_verdict: str = ""
    confidence_score: float = 0.8

    @field_validator("issues", mode="before")
    @classmethod
    def _coerce_issues(cls, v):
        if not isinstance(v, list):
            return []
        result = []
        for item in v:
            if isinstance(item, dict):
                result.append(item)
            elif isinstance(item, str):
                result.append({"title": item, "problem": item})
        return result

    @field_validator("constraint_compliance", "did_well", "edge_cases", mode="before")
    @classmethod
    def _coerce_str_list(cls, v):
        if not isinstance(v, list):
            return []
        return [str(i) for i in v]
