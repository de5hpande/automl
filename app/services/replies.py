"""Plain-language replies after a change is applied (facts from code, no LLM)."""

import re

from app.preprocessing.builder import PreparedData
from app.preprocessing.recipe import Recipe

_PLURAL = re.compile(r"\b(\d[\d,]*) ((?:[\w-]+ ){0,2}?)(\w+?)\(s\)")  # '2 missing value(s)'


def tidy(text: str) -> str:
    """'1 value(s)' -> '1 value', '3 value(s)' -> '3 values'."""
    return _PLURAL.sub(lambda m: f"{m[1]} {m[2]}{m[3]}" + ("" if m[1] == "1" else "s"), text)


def describe_saved(version: int, before: tuple[int, int], after: tuple[int, int], changes: list[str]) -> str:
    """After an approved change: what changed, and that everything continues from this version."""
    size = f"{before[0]:,} → {after[0]:,} rows, {before[1]} → {after[1]} columns"
    lines = [f"Done - your data is saved as **version {version}** ({size}).", "", "What changed:"]
    lines += [f"- {tidy(change)}" for change in changes]
    lines += ["", f"Everything from here on uses version {version}."]
    return "\n".join(lines)


def describe_prepared(prepared: PreparedData, recipe: Recipe, version: int) -> str:
    """After ML preparation: what the user now has, in plain words."""
    details = prepared.details
    lines = [
        f"Your data is ready for a model that predicts **{recipe.target}**.",
        "",
        f"- **{details['train_rows']:,} training rows**: the model learns from these.",
        f"- **{details['test_rows']:,} test rows**: kept aside to check the model on rows it has never seen.",
        f"- **{len(details['features'])} model columns**: every column is now a number "
        "(categories became 0/1 columns or ranks, extreme values were capped).",
    ]
    if added := details.get("added_rows"):
        lines.append(
            f"- **{added:,} extra training examples** of the smaller class were added so both classes "
            "count equally; the test rows are untouched."
        )
    lines += [
        "",
        f"Your cleaned data (version {version}) is unchanged; this prepared copy is saved separately. "
        "Next step: training a model.",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Manual check:  python app/services/replies.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(describe_saved(
        2, (10683, 11), (10461, 13),
        ["Merged 3 value(s) in 1 column(s): 'No Info' -> 'No info'", "Removed 1 duplicate row(s)",
         "Filled 2 missing value(s) in 2 column(s)", "Removed 222 duplicate row(s)"],
    ))
