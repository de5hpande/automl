"""CleaningPlanner: turns a DatasetProfile into a proposed cleaning plan.

The plan is a list of tool calls that the user approves, rejects or edits
before anything runs. Strategy pattern:
    RuleCleaningPlanner - simple, predictable rules (now)
    an LLM planner can be added later with the same interface.
"""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from app.executors.tool_planner import ToolCall
from app.services.profiling_service import DatasetProfile


class PlanStep(ToolCall):
    """One tool call plus why it's proposed (shown in the UI)."""

    reason: str = ""


class CleaningPlan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)   # things left alone on purpose, for the user to decide


class CleaningPlanner(ABC):
    @abstractmethod
    def plan(self, profile: DatasetProfile, available_tools: list[str]) -> CleaningPlan:
        """Propose steps using only the tools in `available_tools`."""


class RuleCleaningPlanner(CleaningPlanner):
    """1) Drop duplicate rows.  2) Fill missing values in normal columns.

    Columns that are IDs, possible leakage, mostly missing or dates are NOT
    filled automatically: they go into `notes` for the user to decide.
    """

    SKIP_FLAGS = {"identifier", "possible_leakage", "high_missing"}

    def plan(self, profile: DatasetProfile, available_tools: list[str]) -> CleaningPlan:
        plan = CleaningPlan()

        if profile.duplicate_rows and "drop_duplicates" in available_tools:
            plan.steps.append(
                PlanStep(name="drop_duplicates", reason=f"{profile.duplicate_rows} duplicate row(s) found")
            )

        fill: list[str] = []
        for column in profile.columns:
            if not column.missing:
                continue
            skipped = self.SKIP_FLAGS & set(column.flags)
            if skipped:
                plan.notes.append(f"'{column.name}': {column.missing_pct}% missing, left as is ({', '.join(sorted(skipped))})")
            elif column.kind in ("datetime", "empty"):
                plan.notes.append(f"'{column.name}': {column.missing} missing {column.kind} value(s), left as is")
            else:
                fill.append(column.name)

        if fill and "fill_missing" in available_tools:
            plan.steps.append(
                PlanStep(
                    name="fill_missing",
                    args={"columns": fill, "strategy": "auto"},
                    reason=f"Missing values in {', '.join(fill)} (median for numbers, 'Unknown' for text)",
                )
            )
        return plan


# ----------------------------------------------------------------------
# Manual check:  python app/services/cleaning_planner.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    from app.services.profiling_service import ProfilingService

    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 2, 3, 4, 5],
            "plan": ["basic", "pro", "pro", None, "basic", "pro"],
            "months": [12, 30, 30, None, 5, 8],
            "signup_date": ["2025-01-03", "2025-02-11", "2025-02-11", "2025-03-09", None, "2025-04-20"],
            "churn_date": [None, "2025-06-01", "2025-06-01", None, None, None],
            "churned": [0, 1, 1, 0, 0, 1],
        }
    )
    profile = ProfilingService().profile(data, "customers.csv")
    plan = RuleCleaningPlanner().plan(profile, ["drop_duplicates", "fill_missing"])

    print("Steps:")
    for step in plan.steps:
        print(f"  - {step.name} {step.args}  <- {step.reason}")
    print("Notes:")
    for note in plan.notes:
        print("  -", note)
