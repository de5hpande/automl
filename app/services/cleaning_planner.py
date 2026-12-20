"""CleaningPlanner: turns a DatasetProfile into a proposed cleaning plan.

The plan is a list of tool calls that the user approves, rejects or edits
before anything runs. Strategy pattern:
    RuleCleaningPlanner - simple, predictable rules (now)
    an LLM planner can be added later with the same interface.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from app.executors.tool_planner import ToolCall
from app.services.profiling_service import ColumnProfile, DatasetProfile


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


AddStep = Callable[[str, dict[str, Any], str], None]


class RuleCleaningPlanner(CleaningPlanner):
    """Builds an ordered plan from the profile's flags and hints:

        1. standardize_missing    placeholder text -> missing
        2. normalize_text         extra spaces / odd unicode
        3. fix_category_typos     spelling variants
        4. to_boolean / convert_types / parse_dates   text that is really true-false / numbers / dates
        5. drop_columns           columns that are (almost) empty
        6. add_missing_indicator  columns with many (but not most) values missing
        7. fill_missing           remaining gaps in category / number / true-false columns
                                  (most frequent value for true/false; free text and IDs are left as is)
        8. drop_duplicates        last, so rows that became identical are caught too

    Only columns that exist at that point are named: the one step that removes
    columns (5) is computed first and those columns are left out of every other step.
    IDs, possible leakage and the target are never converted or filled; constant,
    skewed, rare-category and mostly-missing columns become notes for the user.
    Conversions use on_error='set_missing' so one odd value can't stop the whole plan;
    the reason says how many values would be lost.
    """

    DROP_MISSING_PCT = 90     # drop a column at or above this % missing
    HIGH_MISSING_PCT = 50     # at or above: not filled automatically (a note instead)
    INDICATOR_PCT = 20        # at or above (and below HIGH): add a was-missing flag before filling
    RARE_PLACEHOLDER_PCT = 1  # in ID-like / free-text columns, rarer placeholders are probably real values
    PROTECTED_FLAGS = {"identifier", "possible_leakage"}
    CONVERSION_ORDER: tuple[str, ...] = (
        "to_boolean", "convert_types", "parse_duration", "parse_time_of_day", "parse_quantity", "parse_dates"
    )
    CONVERSION_LABEL = {
        "to_boolean": "True/false values stored as text",
        "convert_types": "Numbers stored as text",
        "parse_duration": "Durations stored as text (become minutes)",
        "parse_time_of_day": "Times of day stored as text (become hour and minute)",
        "parse_quantity": "Numbers with a unit or word stored as text",
        "parse_dates": "Dates stored as text",
    }
    KIND_AFTER = {
        "to_boolean": "boolean", "convert_types": "numeric", "parse_duration": "numeric",
        "parse_time_of_day": "numeric", "parse_quantity": "numeric", "parse_dates": "datetime",
    }

    def plan(self, profile: DatasetProfile, available_tools: list[str]) -> CleaningPlan:
        plan = CleaningPlan()
        tools = set(available_tools)

        renamed: dict[str, list[str]] = {}  # conversions that rename/split columns ('Duration' -> 'Duration_min')

        def add(name: str, args: dict[str, Any], reason: str) -> None:
            if name not in tools:  # a removed tool simply drops out of the plan
                return
            if "columns" in args:  # later steps must use the names the earlier steps created
                args = {**args, "columns": [n for c in args["columns"] for n in renamed.get(c, [c])]}
            plan.steps.append(PlanStep(name=name, args=args, reason=reason))
            if name in self.CONVERSION_ORDER:
                for column in args.get("columns", []):
                    suffixes = column_hint_suffixes.get(column) or []
                    if suffixes:
                        renamed[column] = [f"{column}{s}" for s in suffixes]

        column_hint_suffixes = {
            c.name: c.hints.conversion.new_suffixes for c in profile.columns if c.hints.conversion
        }

        protected = {c.name for c in profile.columns if self.PROTECTED_FLAGS & set(c.flags)}
        if profile.target_guess:
            protected.add(profile.target_guess)
        # Missing values once the PLANNED placeholders become missing (kept 'real' values don't count).
        keep_tokens = {c.name for c in profile.columns if self._probably_real_values(c, profile)}
        missing = {
            c.name: c.missing + (0 if c.name in keep_tokens else c.hints.placeholder_count)
            for c in profile.columns
        }
        pct = {name: 100 * m / profile.rows if profile.rows else 0.0 for name, m in missing.items()}
        dropped = {
            c.name for c in profile.columns if c.name not in protected and pct[c.name] >= self.DROP_MISSING_PCT
        }
        active = [c for c in profile.columns if c.name not in dropped]

        self._text_steps(active, protected, keep_tokens, add, plan.notes)
        converted = self._conversion_steps(active, protected, add)
        if dropped:
            gone = [c for c in profile.columns if c.name in dropped]
            add(
                "drop_columns",
                {"columns": _names(gone)},
                "Almost empty: " + _describe(gone, lambda c: f"{pct[c.name]:.0f}% missing"),
            )
        self._missing_steps(profile, active, protected, converted, missing, pct, add, plan.notes)
        if profile.duplicate_rows:
            add("drop_duplicates", {}, f"At least {profile.duplicate_rows} duplicate row(s)")
        self._notes(profile, plan.notes)
        return plan

    # ------------------------------------------------------------------
    def _probably_real_values(self, column: ColumnProfile, profile: DatasetProfile) -> bool:
        """A placeholder that is rare in an ID-like / free-text column is probably a real value
        (e.g. the ticker 'NAN'); real placeholders repeat (CQS Symbol has thousands of blanks)."""
        count = column.hints.placeholder_count
        share = 100 * count / profile.rows if profile.rows else 0.0
        return column.kind == "text" and 0 < count and share < self.RARE_PLACEHOLDER_PCT

    def _text_steps(
        self,
        columns: list[ColumnProfile],
        protected: set[str],
        keep_tokens: set[str],
        add: AddStep,
        notes: list[str],
    ) -> None:
        for c in columns:
            if c.name in keep_tokens:
                notes.append(
                    f"'{c.name}': {', '.join(c.hints.placeholder_examples)} look(s) like 'missing' "
                    "but may be real values in this ID-like column - left as is"
                )
        tokens = [c for c in columns if c.hints.placeholder_count and c.name not in keep_tokens]
        if tokens:
            add(
                "standardize_missing",
                {"columns": _names(tokens)},
                "Placeholders that mean 'missing' (' ', 'N/A', 'null'...): "
                + _describe(tokens, lambda c: str(c.hints.placeholder_count)),
            )
        spaced = [c for c in columns if c.hints.whitespace_values]
        if spaced:
            add(
                "normalize_text",
                {"columns": _names(spaced)},
                "Extra spaces or odd characters: " + _describe(spaced, lambda c: str(c.hints.whitespace_values)),
            )
        typos = [c for c in columns if c.hints.typo_variants and c.name not in protected]
        if typos:
            add(
                "fix_category_typos",
                {"columns": _names(typos)},
                "Spelling variants: "
                + _describe(
                    typos,
                    lambda c: ", ".join(f"'{a}' -> '{b}'" for a, b in list(c.hints.typo_examples.items())[:2]),
                ),
            )

    def _conversion_steps(self, columns: list[ColumnProfile], protected: set[str], add: AddStep) -> dict[str, str]:
        """One step per (tool, args) group, in CONVERSION_ORDER. Returns {column: tool}."""
        groups: dict[tuple[str, tuple], list[ColumnProfile]] = {}
        for c in columns:
            hint = c.hints.conversion
            if hint and c.name not in protected:
                groups.setdefault((hint.tool, tuple(sorted(hint.args.items()))), []).append(c)

        converted: dict[str, str] = {}
        for tool in self.CONVERSION_ORDER:
            for (name, args_key), cols in groups.items():
                if name != tool:
                    continue
                reason = f"{self.CONVERSION_LABEL[tool]}: {', '.join(_names(cols))}"
                lossy = [c for c in cols if c.hints.conversion.failure_share]
                if lossy:
                    reason += "; values that don't fit become missing: " + "; ".join(
                        f"{c.name} ~{c.hints.conversion.failure_share:.1%} e.g. {c.hints.conversion.examples[:3]}"
                        for c in lossy
                    )
                add(tool, {**dict(args_key), "columns": _names(cols), "on_error": "set_missing"}, reason)
                converted.update({c.name: tool for c in cols})
        return converted

    def _missing_steps(
        self,
        profile: DatasetProfile,
        columns: list[ColumnProfile],
        protected: set[str],
        converted: dict[str, str],
        missing: dict[str, int],
        pct: dict[str, float],
        add: AddStep,
        notes: list[str],
    ) -> None:
        indicate: list[ColumnProfile] = []
        fill: list[ColumnProfile] = []
        fill_mode: list[ColumnProfile] = []
        for c in columns:
            if not missing[c.name]:
                continue
            share = pct[c.name]
            kind = self.KIND_AFTER.get(converted.get(c.name, ""), c.kind)
            if c.name == profile.target_guess:
                notes.append(
                    f"'{c.name}' (likely target): {missing[c.name]} missing - never filled; "
                    "rows without a target are dropped for training"
                )
            elif c.name in protected:
                reasons = ", ".join(sorted(self.PROTECTED_FLAGS & set(c.flags)))
                notes.append(f"'{c.name}': {share:.0f}% missing, left as is ({reasons})")
            elif share >= self.HIGH_MISSING_PCT:
                notes.append(
                    f"'{c.name}': {share:.0f}% missing - not filled automatically; "
                    "consider drop_columns or add_missing_indicator"
                )
            elif kind in ("datetime", "empty"):
                notes.append(f"'{c.name}': {missing[c.name]} missing date value(s), left as is")
            elif kind == "text":
                notes.append(f"'{c.name}': {share:.0f}% missing in a free-text / ID-like column - left as is")
            else:
                if share >= self.INDICATOR_PCT:
                    indicate.append(c)
                (fill_mode if kind == "boolean" else fill).append(c)

        if indicate:
            add(
                "add_missing_indicator",
                {"columns": _names(indicate)},
                f"Many values missing (>= {self.INDICATOR_PCT}%); keep 'was missing' as a feature: "
                + _describe(indicate, lambda c: f"{pct[c.name]:.0f}%"),
            )
        if fill:
            add(
                "fill_missing",
                {"columns": _names(fill), "strategy": "auto"},
                f"Missing values in {', '.join(_names(fill))} (median for numbers, 'Unknown' for text)",
            )
        if fill_mode:
            add(
                "fill_missing",
                {"columns": _names(fill_mode), "strategy": "mode"},
                f"Missing true/false values in {', '.join(_names(fill_mode))} (most frequent value)",
            )

    def _notes(self, profile: DatasetProfile, notes: list[str]) -> None:
        """Things the user should decide; never changed automatically."""
        for c in profile.columns:
            flags = set(c.flags)
            if "identifier" in flags:
                notes.append(f"'{c.name}' looks like an ID - exclude it from training")
            if "possible_leakage" in flags:
                notes.append(f"'{c.name}' may reveal the outcome - exclude it from training")
            if "constant" in flags:
                notes.append(f"'{c.name}' has a single value - consider drop_columns")
            if "rare_categories" in flags:
                notes.append(
                    f"'{c.name}': {c.hints.rare_categories} rare categories (<1% of rows) - "
                    "grouped during training, or use group_rare_categories"
                )
            if "skewed" in flags:
                notes.append(f"'{c.name}' is skewed - a log/power transform will be considered during training")
            if c.hints.problem:
                notes.append(f"'{c.name}': {c.hints.problem}")
        if profile.imbalanced_target:
            shares = ", ".join(f"{k}: {v:.0%}" for k, v in (profile.target_balance or {}).items())
            notes.append(
                f"Target '{profile.target_guess}' is imbalanced ({shares}) - "
                "training will use stratified splits and class weights"
            )


def _names(columns: list[ColumnProfile]) -> list[str]:
    return [c.name for c in columns]


def _describe(columns: list[ColumnProfile], detail: Callable[[ColumnProfile], str], limit: int = 6) -> str:
    """'city (3), plan (1) and 4 more' - keeps reasons short in the UI."""
    parts = [f"{c.name} ({detail(c)})" for c in columns[:limit]]
    more = f" and {len(columns) - limit} more" if len(columns) > limit else ""
    return ", ".join(parts) + more


# ----------------------------------------------------------------------
# Manual check:  python app/services/cleaning_planner.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    from app.services.profiling_service import ProfilingService
    from app.tools.registry import tool_registry

    n = 60
    data = pd.DataFrame(
        {
            "customer_id": range(n),
            "city": (["Delhi"] * 20 + ["Mumbai"] * 20 + ["Dehli", "delhi ", " Mumbai", "N/A"] * 5)[:n],
            "months": [12, 30, None, 5, 8, 40] * 10,
            "price": (["$10", "$30", "$12", "-", "$8", "$1,200"] * 10),
            "autopay": (["Y", "N", None, "Y", "N", "Y"] * 10),
            "income": ([50_000, None, None, 72_000, 61_000] * 12),
            "notes": [None] * (n - 2) + ["call back", "vip"],
            "signup_date": (["2025-01-03", "2025-02-11", None, "2025-03-09", "2025-04-20", "2025-05-01"] * 10),
            "churn_date": [None] * (n - 6) + ["2025-06-01"] * 6,
            "churned": [0] * 51 + [1] * 9,
        }
    )
    data = pd.concat([data, data.head(2)], ignore_index=True)  # 2 duplicate rows

    tool_registry.discover()
    profile = ProfilingService().profile(data, "customers.csv")
    plan = RuleCleaningPlanner().plan(profile, tool_registry.names())

    print("Steps:")
    for i, step in enumerate(plan.steps, 1):
        print(f"  {i}. {step.name} {step.args}\n       <- {step.reason}")
    print("Notes:")
    for note in plan.notes:
        print("  -", note)
