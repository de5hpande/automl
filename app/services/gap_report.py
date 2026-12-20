"""Plain-language summary of a dataset's gaps, shown right after upload.

No approval card yet: the bot explains first, and the cleaning plan card opens
only when the user asks for it ("clean it", or "yes" to this offer).
"""

from app.services.cleaning_planner import CleaningPlan
from app.services.profiling_service import ColumnProfile, DatasetProfile

OFFER = "Say **\"clean it\"** and I'll show you the exact changes to approve, or ask me anything about the data."


def describe_gaps(profile: DatasetProfile, plan: CleaningPlan) -> str:
    """Markdown message: overview, cleaning needed, facts worth knowing, and the offer."""
    lines = [
        f"I've checked **{profile.dataset_name}**: {profile.rows:,} rows, {profile.column_count} columns."
        + _dataset_kind(profile)
    ]
    if plan.steps:
        lines.append(f"**Cleaning needed ({len(plan.steps)}):**")
        lines.append("\n".join(f"{i}. {step.reason}" for i, step in enumerate(plan.steps, 1)))
    else:
        lines.append("**No cleaning needed** - the data looks clean.")
    if facts := worth_knowing(profile):
        lines.append("**Also worth knowing:**")
        lines.append("\n".join(f"- {fact}" for fact in facts))
    lines.append(OFFER if plan.steps else "Ask me anything about the data.")
    return "\n\n".join(lines)


def worth_knowing(profile: DatasetProfile) -> list[str]:
    """Facts from the profile that the cleaning plan doesn't act on (yet)."""
    facts: list[str] = []

    patterns: dict[tuple[str, str], list[str]] = {}  # (column, values) -> columns missing only there
    for c in profile.columns:
        for column, values in (c.missing_when or {}).items():
            patterns.setdefault((column, ", ".join(values)), []).append(c.name)
    for (column, values), names in patterns.items():
        verb, pronoun = ("is", "it's") if len(names) == 1 else ("are", "they're")
        facts.append(
            f"{_join(names)} {verb} empty only when {column} is {values}, "
            f"so {pronoun} \"not applicable\" there, not missing"
        )

    copies: dict[str, list[str]] = {}
    for c in profile.columns:
        if c.same_as:
            copies.setdefault(c.same_as, []).append(c.name)
    for original, names in copies.items():
        verb = "repeats" if len(names) == 1 else "repeat"
        facts.append(f"{_join(names)} {verb} {original} in almost every row, so probably not needed")

    constant = _named(profile.columns, "constant")
    near = _named(profile.columns, "near_constant")
    if constant:
        facts.append(f"{_join(constant)} {'has' if len(constant) == 1 else 'have'} the same value in every row")
    if near:
        facts.append(f"{_join(near)} almost always {'has' if len(near) == 1 else 'have'} the same value")

    facts += [f"{c.name}: {c.outliers} unusually small or large value(s) (outliers)" for c in profile.columns if c.outliers]
    return facts


def _dataset_kind(profile: DatasetProfile) -> str:
    if profile.dataset_type == "modeling":
        return f" **{profile.target_guess}** looks like the column to predict."
    if profile.dataset_type == "reference":
        return " It looks like a reference list, with no column to predict."
    return ""


def _named(columns: list[ColumnProfile], flag: str) -> list[str]:
    return [c.name for c in columns if flag in c.flags]


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ----------------------------------------------------------------------
# Manual check:  python app/services/gap_report.py [path/to/file.csv]
#   Default file: symbols_valid_meta.csv in the project folder.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    import pandas as pd

    from app.services.cleaning_planner import RuleCleaningPlanner
    from app.services.profiling_service import ProfilingService
    from app.tools.registry import tool_registry

    path = Path(sys.argv[1] if len(sys.argv) > 1 else "symbols_valid_meta.csv")
    tool_registry.discover()
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])  # same settings as upload
    data_profile = ProfilingService().profile(df, path.name)
    print(describe_gaps(data_profile, RuleCleaningPlanner().plan(data_profile, tool_registry.names())))
