"""Tool: merge spelling variants of the same category ('Dehli' -> 'Delhi', 'mumbai ' -> 'Mumbai').

How it works for each column:
  1. Values that differ only in case, spaces or unicode are always the same category.
  2. Remaining groups are compared by edit distance (rapidfuzz OSA: a missing, extra,
     wrong or swapped letter is one edit). The edits allowed grow with word length,
     so short codes ('CA' vs 'CT') are never merged.
  3. Groups are visited from most to least frequent; a rarer group joins the first
     frequent group it is close to. The most common original spelling wins.
Numbers inside values must match exactly ('Model 3' never merges with 'Model 5').

Two safety guards stop real, different values from being merged:
  * Word by word: both values must have the same words, and each word that differs must be
    long enough for a real typo. A change inside a short word ('DEL -> BLR -> COK' vs
    'DEL -> BOM -> COK') changes a code, so it means a different value.
  * Common values are real: a "variant" with more than 30 rows and over 5% of the main
    spelling's rows is a category of its own, not a typo.
The result is a proposed version, so the user sees every merge before it is applied.
"""

import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field
from rapidfuzz.distance import OSA

from app.core.exceptions import ToolError
from app.tools.base import BaseDataTool, ToolCategory, ToolResult, category_columns, text_key, text_mask
from app.tools.registry import register_tool

Strictness = Literal["strict", "normal", "loose"]

# (minimum length of the shorter word, edits allowed), checked from the first rule down.
_EDIT_RULES: dict[str, tuple[tuple[int, int], ...]] = {
    "strict": ((8, 1),),
    "normal": ((10, 2), (5, 1)),
    "loose": ((14, 3), (8, 2), (4, 1)),
}
_DIGITS = re.compile(r"\d+")
_WORDS = re.compile(r"[^\W_]+")  # runs of letters/digits: 'del → blr' -> ['del', 'blr']
COMMON_VARIANT_ROWS = 30  # a variant with more rows than this ...
COMMON_VARIANT_SHARE = 0.05  # ... and over 5% of the main spelling's rows is a real category
MAX_DISTINCT = 2000  # more distinct values than this = IDs or free text, not categories


class FixCategoryTyposArgs(BaseModel):
    """Arguments the LLM can pass to fix_category_typos."""

    columns: list[str] | None = Field(
        default=None,
        description="Columns to fix. Leave empty for every text column that looks like a category.",
    )
    strictness: Strictness = Field(
        default="normal",
        description="How different two spellings may be: 'strict' (long words, 1 letter), "
        "'normal' (default) or 'loose' (more letters; check the result carefully).",
    )
    keep_separate: list[str] = Field(
        default_factory=list,
        description="Values that must never be merged with anything, e.g. ['Austin', 'Austen'].",
    )


@register_tool
class FixCategoryTyposTool(BaseDataTool):
    """Merges near-identical spellings of a category into its most common spelling."""

    name = "fix_category_typos"
    description = (
        "Find and merge spelling variants of the same category in text columns, e.g. 'Dehli', "
        "'delhi ' and 'DELHI' -> 'Delhi'. Uses edit distance with safe limits; the most common "
        "spelling wins. Never merges different codes ('BLR' vs 'BOM') or values common enough to be "
        "real categories. Use keep_separate for real categories that look alike. "
        "Best after standardize_missing and normalize_text."
    )
    category = ToolCategory.CLEANING
    args_schema = FixCategoryTyposArgs

    def run(self, df: pd.DataFrame, args: FixCategoryTyposArgs) -> ToolResult:
        self.require_columns(df, args.columns)
        protected = {text_key(v) for v in args.keep_separate}

        report: dict[str, dict[str, Any]] = {}
        for column in args.columns or category_columns(df):
            was_category = isinstance(df[column].dtype, pd.CategoricalDtype)
            series = df[column].astype(object) if was_category else df[column]
            is_text = text_mask(series)
            counts = series[is_text].value_counts()  # sorted: most frequent first
            if len(counts) > MAX_DISTINCT:
                raise ToolError(
                    f"'{column}' has {len(counts)} different values; it looks like IDs or free text, not categories"
                )

            mapping = self._build_mapping(counts, args.strictness, protected)
            if not mapping:
                continue
            series = series.copy()
            series[is_text] = series[is_text].replace(mapping)
            df[column] = series.astype("category") if was_category else series
            report[column] = {
                "mapping": mapping,
                "values_changed": int(counts[list(mapping)].sum()),
                "distinct_before": len(counts),
                "distinct_after": int(series[is_text].nunique()),
            }

        return ToolResult(summary=self._summary(report), df=df, details={"columns": report})

    # ------------------------------------------------------------------
    def _build_mapping(self, counts: pd.Series, strictness: Strictness, protected: set[str]) -> dict[str, str]:
        """Return {variant spelling: winning spelling} for one column."""
        # 1) Spellings with the same key (case/space/unicode) are one group.
        groups: dict[str, list[str]] = {}
        totals: dict[str, int] = {}
        for value, count in counts.items():
            key = text_key(value)
            groups.setdefault(key, []).append(value)
            totals[key] = totals.get(key, 0) + int(count)

        # 2) From most to least frequent: join the first close, more frequent group, else lead a new one.
        leader_of: dict[str, str] = {}
        leaders: list[str] = []
        for key in sorted(groups, key=lambda k: -totals[k]):
            match = None
            if key not in protected:
                match = next(
                    (
                        lead
                        for lead in leaders
                        if lead not in protected
                        and self._close(key, lead, strictness)
                        and not _too_common(totals[key], totals[lead])
                    ),
                    None,
                )
            leader_of[key] = match or key
            if match is None:
                leaders.append(key)

        # 3) Every spelling maps to the most common spelling of its leader group.
        mapping: dict[str, str] = {}
        for key, spellings in groups.items():
            winner = groups[leader_of[key]][0]
            mapping.update({s: winner for s in spellings if s != winner})
        return mapping

    @staticmethod
    def _close(a: str, b: str, strictness: Strictness) -> bool:
        """True if a and b are the same words except for small typos inside long-enough words.
        A difference inside a short word (a code like 'BLR' vs 'BOM') means a different value."""
        if _DIGITS.findall(a) != _DIGITS.findall(b):
            return False
        words_a, words_b = _WORDS.findall(a), _WORDS.findall(b)
        if len(words_a) != len(words_b):
            return "".join(words_a) == "".join(words_b)  # only spacing differs: 'new york' / 'newyork'
        differing = [(x, y) for x, y in zip(words_a, words_b) if x != y]
        return bool(differing) and all(_word_close(x, y, strictness) for x, y in differing)

    @staticmethod
    def _summary(report: dict[str, dict[str, Any]]) -> str:
        if not report:
            return "No spelling variants found"
        total = sum(r["values_changed"] for r in report.values())
        examples = [f"'{a}' -> '{b}'" for r in report.values() for a, b in r["mapping"].items()][:6]
        return f"Merged {total} value(s) in {len(report)} column(s): " + ", ".join(examples)


def _word_close(a: str, b: str, strictness: Strictness) -> bool:
    """True if one word is within the allowed edits for its length."""
    shorter = min(len(a), len(b))
    allowed = next((edits for min_len, edits in _EDIT_RULES[strictness] if shorter >= min_len), 0)
    return allowed > 0 and OSA.distance(a, b, score_cutoff=allowed) <= allowed


def _too_common(variant_rows: int, main_rows: int) -> bool:
    """A frequent 'variant' is a real category (e.g. a different route), not a typo."""
    return variant_rows > COMMON_VARIANT_ROWS and variant_rows > COMMON_VARIANT_SHARE * main_rows


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/fix_category_typos.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    city = (
        ["Delhi"] * 5 + ["Dehli", "delhi ", "DELHI"]
        + ["Mumbai"] * 4 + ["Mumbay"]
        + ["Austria"] * 3 + ["Australia"] * 3
        + ["Model 3", "Model 5", "CA", "CT"] * 2
    )
    data = pd.DataFrame({"city": city, "id": [f"row{i}" for i in range(len(city))]})
    tool = FixCategoryTyposTool()

    result = tool.execute(data)  # 'id' is skipped automatically (every value unique)
    print(result.summary)
    print(result.details["columns"]["city"]["mapping"])
    print(result.df["city"].value_counts().to_dict(), "\n")

    kept = tool.execute(data, {"keep_separate": ["Mumbay"]})
    print("keep_separate:", kept.details["columns"]["city"]["mapping"])

    # Guards: codes inside routes are never merged; a common look-alike is a real category;
    # a rare real typo in the same column is still fixed; multi-word typos still work.
    route = (
        ["DEL → BOM → COK"] * 200 + ["DEL → BLR → COK"] * 2
        + ["Hyderabad"] * 500 + ["Hyderabaad"] * 40
        + ["Secunderabad"] * 500 + ["Secundrabad"] * 3
        + ["Los Angeles"] * 20 + ["Los Angles"]
    )
    guarded = tool.execute(pd.DataFrame({"route": route}))
    print("\nguards:", guarded.details["columns"]["route"]["mapping"])
    print("expect: only 'Secundrabad' and 'Los Angles' merged (codes and the common 'Hyderabaad' kept)")
