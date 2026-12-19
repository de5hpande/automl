"""Tool: merge very rare categories into one 'Other' category.

A category seen in only a handful of rows can't be learned by a model and adds noise
(and, after one-hot encoding, many useless columns). Note: for training, Phase 2 has
a fitted 'rare_grouping' step; this tool is for when the user asks for it on the data.
"""

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.tools.base import BaseDataTool, ToolCategory, ToolResult, category_columns, text_mask
from app.tools.registry import register_tool


class GroupRareCategoriesArgs(BaseModel):
    """Arguments the LLM can pass to group_rare_categories."""

    columns: list[str] | None = Field(
        default=None,
        description="Columns to group. Leave empty for every text column that looks like a category.",
    )
    min_share: float = Field(
        default=0.01,
        gt=0,
        lt=0.5,
        description="Categories below this share of rows are grouped (default 0.01 = 1%).",
    )
    other_label: str = Field(default="Other", min_length=1, description="Name of the grouped category.")


@register_tool
class GroupRareCategoriesTool(BaseDataTool):
    """Replaces categories rarer than min_share with other_label."""

    name = "group_rare_categories"
    description = (
        "Merge rare categories (below a share of rows, default 1%) into one category such as 'Other', "
        "so a column has fewer, better-supported categories."
    )
    category = ToolCategory.CLEANING
    args_schema = GroupRareCategoriesArgs

    def run(self, df: pd.DataFrame, args: GroupRareCategoriesArgs) -> ToolResult:
        self.require_columns(df, args.columns)

        report: dict[str, dict[str, Any]] = {}
        for column in args.columns or category_columns(df):
            was_category = isinstance(df[column].dtype, pd.CategoricalDtype)
            series = df[column].astype(object) if was_category else df[column].copy()
            is_text = text_mask(series)
            share = series[is_text].value_counts(normalize=True)
            rare = [v for v, s in share.items() if s < args.min_share and v != args.other_label]
            if len(rare) < 2:  # grouping a single value would only rename it
                continue

            hits = is_text & series.isin(rare)
            series[hits] = args.other_label
            df[column] = series.astype("category") if was_category else series
            report[column] = {
                "grouped": rare[:20],
                "categories_grouped": len(rare),
                "rows_affected": int(hits.sum()),
                "distinct_before": len(share),
                "distinct_after": int(series[is_text].nunique()),
            }

        if report:
            parts = [f"{c}: {r['distinct_before']} -> {r['distinct_after']}" for c, r in report.items()]
            summary = f"Grouped rare categories into '{args.other_label}' ({'; '.join(parts)})"
        else:
            summary = "No rare categories to group"
        return ToolResult(summary=summary, df=df, details={"columns": report})


# ----------------------------------------------------------------------
# Manual check:  python app/tools/cleaning/group_rare_categories.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    plans = ["basic"] * 60 + ["pro"] * 35 + ["gold", "silver", "trial", "legacy", "beta"]
    data = pd.DataFrame({"plan": plans})
    tool = GroupRareCategoriesTool()

    result = tool.execute(data, {"min_share": 0.02})
    print(result.summary, result.details["columns"]["plan"]["grouped"])
    print(result.df["plan"].value_counts().to_dict())

    as_cat = tool.execute(data.astype("category"), {"min_share": 0.02, "other_label": "Rare"})
    print("category dtype:", as_cat.df["plan"].dtype, as_cat.df["plan"].value_counts().to_dict())
