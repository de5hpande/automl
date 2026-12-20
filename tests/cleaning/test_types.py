"""Every 'wrong type' case: the plan must convert real values and leave codes alone.

Run:  python -m pytest tests/cleaning/test_types.py -q
Cases in NOT_YET wait for a feature; they are expected to fail until it is built.
"""

import pandas as pd
import pytest

from app.services.cleaning_planner import RuleCleaningPlanner
from app.services.data_brief import build_brief
from app.services.profiling_service import ProfilingService
from app.tools.registry import tool_registry

ROWS = 60


def _column(values: list) -> list:
    return (values * (ROWS // len(values) + 1))[:ROWS]


# name: (sample values, expected plan step for this column, or None = must stay untouched)
CASES = {
    "int_text":     (["12", "45", "7", "300"],                        "convert_types:integer"),
    "float_text":   (["12.5", "3.75", "0.5", "100.0"],                "convert_types:number"),
    "money":        (["$1,200", "$350.50", "$75", "$2,000"],          "convert_types:number"),
    "percent":      (["45%", "12.5%", "100%", "0%"],                  "convert_types:number"),
    "euro_decimal": (["1.234,50", "12,75", "3,00", "999,99"],         "convert_types:number"),
    "date_iso":     (["2024-01-15", "2024-02-20", "2024-03-05"],      "parse_dates"),
    "date_dmy":     (["15/01/2024", "20/02/2024", "05/03/2024"],      "parse_dates"),
    "datetime":     (["2024-01-15 10:30:00", "2024-02-20 14:05:00"],  "parse_dates"),
    "yes_no":       (["Yes", "No", "yes", "NO"],                      "to_boolean"),
    "phone":        (["9876543210", "9123456780", "9988776655"],      None),
    "zip_code":     (["00501", "02134", "10001", "90210"],            None),   # leading zeros = a code
    "thousands_k":  (["1.2k", "500", "3k", "2.5M"],                   "convert_types:integer"),
    "date_words":   (["Jan 15, 2024", "Feb 20, 2024", "Mar 5, 2024"], "parse_dates"),
    "with_units":   (["5 kg", "12 kg", "3.5 kg", "7 kg"],             "parse_quantity"),
    "counts":       (["non-stop", "1 stop", "2 stops", "3 stops"],    "parse_quantity"),
    "duration":     (["2h 50m", "19h", "45m", "1h 5m"],               "parse_duration"),
    "time_of_day":  (["10:30", "14:05", "09:00", "23:59"],            "parse_time_of_day"),
    "time_with_day": (["01:10 22 Mar", "13:15", "04:25 10 Jun", "21:35"], "parse_time_of_day"),
    "minutes_or_m": (["5m", "10m", "15m", "30m"],                     None),   # minutes or metres: ask
    "mostly_numbers": (["12", "15", "abc", "20"],                     None),   # junk: ask, don't guess
}
NOT_YET: set[str] = set()  # cases waiting for a feature (strict xfail)


@pytest.fixture(scope="module")
def planned() -> dict[str, list[str]]:
    """Profile + plan once for all cases; return {column: ['tool' or 'tool:to', ...]}."""
    tool_registry.discover()
    df = pd.DataFrame({name: _column(values) for name, (values, _) in CASES.items()})
    plan = RuleCleaningPlanner().plan(ProfilingService().profile(df, "types.csv"), tool_registry.names())
    steps: dict[str, list[str]] = {}
    for step in plan.steps:
        label = f"{step.name}:{step.args['to']}" if "to" in step.args else step.name
        for column in step.args.get("columns", []):
            steps.setdefault(column, []).append(label)
    return steps


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.xfail(reason="step 3", strict=True)) if n in NOT_YET else n for n in CASES],
)
def test_type_plan(name: str, planned: dict[str, list[str]]) -> None:
    expected = CASES[name][1]
    got = planned.get(name, [])
    if expected is None:
        assert got == [], f"'{name}' must stay as it is, but the plan does {got}"
    else:
        assert expected in got, f"'{name}' should get {expected}, plan does {got}"


@pytest.fixture(scope="module")
def profile_notes() -> dict[str, str | None]:
    tool_registry.discover()
    df = pd.DataFrame({name: _column(values) for name, (values, _) in CASES.items()})
    return {c.name: c.hints.problem for c in ProfilingService().profile(df, "types.csv").columns}


@pytest.mark.parametrize("name", ["zip_code", "minutes_or_m", "mostly_numbers"])
def test_unclear_columns_are_explained(name: str, profile_notes: dict[str, str | None]) -> None:
    """Columns left alone on purpose must say why, so the user can decide."""
    assert profile_notes[name], f"'{name}' was skipped without telling the user why"


def test_brief_describes_every_type() -> None:
    """The LLM's data brief must handle every conversion the profiler can suggest."""
    tool_registry.discover()
    df = pd.DataFrame({name: _column(values) for name, (values, _) in CASES.items()})
    brief = build_brief(ProfilingService().profile(df, "types.csv"))
    for tool in ("parse_duration", "parse_time_of_day", "parse_quantity", "parse_dates", "convert_types"):
        assert f"-> {tool}" in brief
