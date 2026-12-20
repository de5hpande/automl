"""DataBrief: a compact text version of the DatasetProfile for LLM prompts.

The profiler works out the facts with code (exact, cheap); the brief hands them to the LLM,
so it can choose tools and write SQL / code knowing the data. One line per column, with the
fixing tool named where one exists (from the tools' own dry runs), capped in size so wide
datasets still fit in a prompt.
"""

from app.services.profiling_service import ColumnProfile, DatasetProfile

MAX_CHARS = 6000   # whole brief
MAX_COLUMNS = 60   # one line each; the rest are only counted
MAX_LINE = 260     # per column line
RARE_PLACEHOLDER_PCT = 1  # same rule as the cleaning planner: rarer 'NAN' / 'NA' in text columns are real values

_CONVERSION_TEXT = {
    "to_boolean": "yes/no",
    "convert_types": "numbers",
    "parse_duration": "durations",
    "parse_time_of_day": "times of day",
    "parse_quantity": "numbers with a unit",
    "parse_dates": "dates",
}


def build_brief(profile: DatasetProfile) -> str:
    """Text for LLM prompts: dataset header, then one line per column."""
    target = f' (likely target: "{profile.target_guess}")' if profile.target_guess else ""
    head = [
        f"Dataset: {profile.dataset_name} - {profile.rows:,} rows, {profile.column_count} columns, "
        f"{profile.duplicate_rows} duplicate rows.",
        f"Kind: {profile.dataset_type}{target}.",
        'Columns ("name" | kind | missing | unique | facts):',
    ]
    lines = [_column_line(c, profile.rows)[:MAX_LINE] for c in profile.columns[:MAX_COLUMNS]]
    if len(profile.columns) > MAX_COLUMNS:
        lines.append(f"... and {len(profile.columns) - MAX_COLUMNS} more columns")
    return "\n".join(head + lines)[:MAX_CHARS]


def _column_line(c: ColumnProfile, rows: int) -> str:
    real = _placeholders_are_real(c, rows)
    missing = str(c.missing)
    if c.hints.placeholder_count and not real:
        missing += f" (+{c.hints.placeholder_count} placeholders)"
    return f'- "{c.name}" | {c.kind} | {missing} | {c.unique} | ' + "; ".join(_facts(c, real))


def _placeholders_are_real(c: ColumnProfile, rows: int) -> bool:
    """A placeholder that is rare in a text / ID column is probably a real value (the ticker 'NAN')."""
    count = c.hints.placeholder_count
    return c.kind == "text" and count > 0 and rows > 0 and 100 * count / rows < RARE_PLACEHOLDER_PCT


def _facts(c: ColumnProfile, real_placeholders: bool = False) -> list[str]:
    """Plain facts, most useful first. Tool names appear where a tool fixes the problem."""
    facts: list[str] = []
    hints, flags = c.hints, set(c.flags)

    if "identifier" in flags:
        facts.append("ID (one per row)")
    if "constant" in flags:
        facts.append("constant (one value)")
    if "near_constant" in flags:
        facts.append("almost always the same value")
    if c.same_as:
        facts.append(f'same values as "{c.same_as}"')
    if "possible_leakage" in flags:
        facts.append("may reveal the outcome (leakage)")
    if hints.placeholder_count and real_placeholders:
        facts.append(f"{', '.join(hints.placeholder_examples[:3])} look like missing markers but are real values - keep")
    elif hints.placeholder_count:
        facts.append(f"placeholders {', '.join(hints.placeholder_examples[:3])} -> standardize_missing")
    for column, values in (c.missing_when or {}).items():
        facts.append(f'empty only when "{column}" is {", ".join(values)} (not applicable)')
    if hints.whitespace_values:
        facts.append(f"{hints.whitespace_values} values with extra spaces -> normalize_text")
    if hints.typo_variants:
        pairs = ", ".join(f"'{a}'->'{b}'" for a, b in list(hints.typo_examples.items())[:3])
        facts.append(f"spelling variants {pairs} -> fix_category_typos")
    if hints.conversion:
        tool = hints.conversion.tool
        facts.append(f"{_CONVERSION_TEXT[tool]} stored as text -> {tool}")
    if hints.problem:
        facts.append(hints.problem)
    if c.stats:
        facts.append(", ".join(f"{k} {c.stats[k]:g}" for k in ("min", "median", "mean", "max") if k in c.stats))
    if c.outliers:
        facts.append(f"{c.outliers} outliers")
    if "skewed" in flags:
        facts.append("skewed")
    if "whole_number" in flags:
        facts.append("whole numbers stored as decimals")
    if c.top_values and "identifier" not in flags:
        top = list(c.top_values.items())[:3]
        facts.append("top: " + ", ".join(f"{k if k.strip() else repr(k)} {v}" for k, v in top))
    if hints.rare_categories >= 2:
        facts.append(f"{hints.rare_categories} rare categories")
    if "high_missing" in flags and not c.missing_when:
        facts.append("mostly missing")
    if c.sample_values and not c.stats and not c.top_values:
        facts.append("e.g. " + ", ".join(repr(v) for v in c.sample_values[:2]))
    return facts


# ----------------------------------------------------------------------
# Manual check:  python app/services/data_brief.py [path/to/file.csv]
#   Default file: symbols_valid_meta.csv in the project folder.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    import pandas as pd

    from app.services.profiling_service import ProfilingService

    path = Path(sys.argv[1] if len(sys.argv) > 1 else "symbols_valid_meta.csv")
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])  # same settings as upload
    brief = build_brief(ProfilingService().profile(df, path.name))
    print(brief)
    print(f"\n({len(brief):,} chars, about {len(brief) // 4:,} tokens)")
