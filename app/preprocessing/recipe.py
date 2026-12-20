"""The preprocessing recipe: what happens to each column before a model is trained.

A recipe is only a plan (JSON-safe), shown to the user for approval. RecipeBuilder
turns it into fitted scikit-learn steps, learned on the training split only.
"""

from typing import Literal

from pydantic import BaseModel, Field

Task = Literal["classification", "regression"]
Action = Literal["one_hot", "ordinal", "label", "target_ordinal", "frequency", "cap_outliers", "keep", "drop"]
Balance = Literal["none", "class_weight", "random_over", "smote"]

ACTION_LABEL: dict[str, str] = {
    "one_hot": "One-hot encoding",
    "ordinal": "Ordinal encoding",
    "label": "Label encoding (0/1)",
    "target_ordinal": "Target-guided ordinal encoding",
    "frequency": "Frequency encoding",
    "cap_outliers": "Cap extreme values",
    "keep": "Keep as it is",
    "drop": "Leave out",
}


class ColumnStep(BaseModel):
    """What happens to one column, and why (shown to the user)."""

    column: str
    action: Action
    order: list[str] | None = None   # ordinal only: categories from lowest to highest
    reason: str = ""


class Recipe(BaseModel):
    target: str
    task: Task
    test_size: float = Field(default=0.2, gt=0, lt=0.5)
    steps: list[ColumnStep] = Field(default_factory=list)
    balance: Balance = "none"
    balance_reason: str = ""
    seed: int = 42
