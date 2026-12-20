"""RecipePlanner: proposes how to prepare each column for a model.

Strategy pattern, like CleaningPlanner: RuleRecipePlanner now, an LLM planner later.
Every decision comes from profile facts (kind, distinct values, order words,
outliers, class shares), and the reason says which fact, in plain words.
"""

import re
from abc import ABC, abstractmethod

import pandas as pd

from app.preprocessing.recipe import Action, Balance, ColumnStep, Recipe, Task
from app.services.profiling_service import ColumnProfile, DatasetProfile

# Known orders, lowest first. A column is ordinal when all its values belong to one list.
ORDER_WORDS: tuple[tuple[str, ...], ...] = (
    ("very low", "low", "medium", "high", "very high"),
    ("xs", "s", "m", "l", "xl", "xxl"),
    ("small", "medium", "large"),
    ("never", "rarely", "sometimes", "often", "always"),
    ("very poor", "poor", "fair", "average", "good", "very good", "excellent"),
    ("strongly disagree", "disagree", "neutral", "agree", "strongly agree"),
    ("primary", "secondary", "high school", "bachelor", "master", "phd"),
    ("junior", "mid", "senior", "lead"),
    ("bronze", "silver", "gold", "platinum"),
    ("basic", "standard", "premium"),
)
_LEADING_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-z]+?)s?\s*$")  # '2 stops', '3 bhk'
_ZERO_WORDS = {"none", "no", "zero", "non-stop", "nonstop"}
FILLER_WORDS = {"unknown", "missing", "n/a", "na", "not available", "other"}  # fill-ins, not part of an order


class RecipePlanner(ABC):
    @abstractmethod
    def plan(self, profile: DatasetProfile, df: pd.DataFrame, target: str) -> Recipe:
        """Propose a recipe to predict `target`."""


class RuleRecipePlanner(RecipePlanner):
    """Per column, from the profile:

        ID / constant / copy / possible leakage  -> leave out
        free text, dates                         -> leave out (text and date features come later)
        true/false                               -> keep (used as 1/0)
        number with outliers                     -> cap at limits learned from training rows
        number                                   -> keep
        category with 2 values                   -> label encoding (0/1)
        category with a natural order            -> ordinal encoding, in that order
        category with few values (<= 15)         -> one-hot encoding
        category with many values                -> target-guided ordinal (regression / yes-no target),
                                                    frequency encoding (target with 3+ classes)
    The target is never encoded as a feature. Class balance only applies to classification.
    """

    ONE_HOT_MAX = 15          # more distinct values than this -> one column per value is too many
    CLASS_MAX = 20            # a numeric target with at most this many values is treated as classes
    BALANCED_SHARE = 0.35     # smallest class at or above this share -> nothing to do
    OVERSAMPLE_SHARE = 0.10   # below this -> create extra training rows of the small class
    SMOTE_MIN_ROWS = 6        # SMOTE needs a few rows of the small class to interpolate between

    def plan(self, profile: DatasetProfile, df: pd.DataFrame, target: str) -> Recipe:
        columns = {c.name: c for c in profile.columns}
        task = self._task(columns[target])
        target_classes = int(df[target].nunique())
        recipe = Recipe(target=target, task=task)
        recipe.steps = [self._step(c, df, task, target_classes) for c in profile.columns if c.name != target]
        recipe.balance, recipe.balance_reason = self._balance(df[target], task)
        return recipe

    # ------------------------------------------------------------------
    def _task(self, target: ColumnProfile) -> Task:
        numeric_many = target.kind == "numeric" and target.unique > self.CLASS_MAX
        return "regression" if numeric_many else "classification"

    def _step(self, col: ColumnProfile, df: pd.DataFrame, task: Task, target_classes: int) -> ColumnStep:
        def step(action: Action, reason: str, order: list[str] | None = None) -> ColumnStep:
            return ColumnStep(column=col.name, action=action, reason=reason, order=order)

        flags = set(col.flags)
        if col.kind == "empty":
            return step("drop", "No values")
        if "identifier" in flags:
            return step("drop", "An ID (different in every row), so it can't help predict")
        if "constant" in flags:
            return step("drop", "Same value in every row, so it tells the model nothing")
        if "possible_leakage" in flags:
            return step("drop", "May be known only after the outcome (would leak the answer)")
        if col.same_as:
            return step("drop", f"Repeats '{col.same_as}'")
        if col.kind == "text":
            return step("drop", "Free text: text features come in a later step")
        if col.kind == "datetime":
            return step("drop", "Dates: weekday/month features come in a later step")
        if col.kind == "boolean":
            return step("keep", "Already true/false (used as 1/0)")
        if col.kind == "numeric":
            if col.outliers:
                return step("cap_outliers", f"{col.outliers} values far outside the usual range; limits are "
                                            "learned from training rows")
            return step("keep", "Already a number")

        values = [str(v) for v in df[col.name].dropna().unique()]
        if len(values) == 2:
            return step("label", f"Only 2 values ({values[0]} / {values[1]}), so one 0/1 column is enough")
        if order := find_order(values):
            fillers = [v for v in values if v.strip().lower() in FILLER_WORDS]
            extra = f" ('{fillers[0]}' is filled with the most common value)" if fillers else ""
            return step("ordinal", f"Values have a natural order: {' < '.join(order)}{extra}", order=order)
        if len(values) <= self.ONE_HOT_MAX:
            return step("one_hot", f"{len(values)} values with no order: one 0/1 column each, no false order")
        if task == "regression" or target_classes == 2:
            return step("target_ordinal", f"{len(values)} values is too many for one-hot; ranked by their "
                                          "average outcome in training rows")
        return step("frequency", f"{len(values)} values is too many for one-hot; replaced by how common each is")

    def _balance(self, target: pd.Series, task: Task) -> tuple[Balance, str]:
        if task == "regression":
            return "none", f"'{target.name}' is a number, so class balance doesn't apply"
        counts = target.value_counts()
        small, share = counts.index[-1], counts.iloc[-1] / counts.sum()
        about = f"smallest class '{small}' is {share:.0%} of rows"
        if share >= self.BALANCED_SHARE:
            return "none", f"Classes are balanced enough ({about})"
        if share >= self.OVERSAMPLE_SHARE:
            return "class_weight", f"Imbalanced: {about}. The model will give it more weight (no rows added)"
        if counts.iloc[-1] >= self.SMOTE_MIN_ROWS:
            return "smote", (f"Very imbalanced: {about}. Extra examples of it are created (SMOTE) in "
                             "training rows only; test rows stay real")
        return "random_over", (f"Very imbalanced: {about}, too few rows for SMOTE. Its training rows are "
                               "repeated; test rows stay real")


def find_order(values: list[str]) -> list[str] | None:
    """Return the values lowest-first if they have a natural order, else None.

    Two kinds: known order words ('low' < 'medium' < 'high'), or the same word with a
    leading count ('non-stop' < '1 stop' < '2 stops'). A number inside a name
    ('Model 3') is not an order.
    """
    keys = {v: v.strip().lower() for v in values if v.strip().lower() not in FILLER_WORDS}
    values = list(keys)
    if len(values) < 3:
        return None
    for words in ORDER_WORDS:
        if set(keys.values()) <= set(words):
            return sorted(values, key=lambda v: words.index(keys[v]))

    counts: dict[str, float] = {}
    units: set[str] = set()
    for value, key in keys.items():
        if key in _ZERO_WORDS:
            counts[value] = 0.0
        elif match := _LEADING_NUMBER.match(key):
            counts[value] = float(match.group(1))
            units.add(match.group(2))
        else:
            return None
    if len(units) == 1 and len(set(counts.values())) == len(values):
        return sorted(values, key=counts.__getitem__)
    return None


# ----------------------------------------------------------------------
# Manual check:  python app/preprocessing/planner.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    from app.services.profiling_service import ProfilingService
    from app.tools.registry import tool_registry

    print(find_order(["2 stops", "non-stop", "1 stop", "3 stops"]), find_order(["High", "low", "Medium"]))
    print(find_order(["Model 3", "Model 5", "Model 7"]), find_order(["Delhi", "Mumbai", "Pune"]))
    print(find_order(["1 stop", "Unknown", "non-stop", "2 stops"]), "\n")

    tool_registry.discover()
    rng = np.random.default_rng(0)
    n = 400
    data = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "city": rng.choice(["Delhi", "Mumbai", "Pune", "Chennai"], n),
        "gender": rng.choice(["Female", "Male"], n),
        "plan": rng.choice(["basic", "standard", "premium"], n),
        "product": rng.choice([f"P{i}" for i in range(40)], n),
        "spend": np.append(rng.normal(100, 20, n - 5), [900, 950, 1000, 1200, 1500]),
        "churned": rng.choice(["No", "Yes"], n, p=[0.93, 0.07]),
    })
    profile = ProfilingService().profile(data, "demo.csv")
    recipe = RuleRecipePlanner().plan(profile, data, "churned")
    print(recipe.task, "|", recipe.balance, "-", recipe.balance_reason)
    for s in recipe.steps:
        print(f"  {s.column:12} {s.action:15} {s.reason}")
