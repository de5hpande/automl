"""ML preparation: encoding choice per column, and nothing learned from test rows.

Run:  python -m pytest tests/preprocessing -q
"""

import numpy as np
import pandas as pd
import pytest

from app.preprocessing.builder import RecipeBuilder
from app.preprocessing.planner import RuleRecipePlanner, find_order
from app.services.profiling_service import ProfilingService
from app.tools.registry import tool_registry

N = 400


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(N)],
        "city": rng.choice(["Delhi", "Mumbai", "Pune", "Chennai"], N),
        "gender": rng.choice(["Female", "Male"], N),
        "plan": rng.choice(["basic", "standard", "premium", "Unknown"], N),
        "product": rng.choice([f"P{i}" for i in range(40)], N),
        "spend": np.append(rng.normal(100, 20, N - 5), [900, 950, 1000, 1200, 1500]),
        "churned": rng.choice(["No", "Yes"], N, p=[0.93, 0.07]),
    })


@pytest.fixture(scope="module")
def recipe(data: pd.DataFrame):
    tool_registry.discover()
    return RuleRecipePlanner().plan(ProfilingService().profile(data, "demo.csv"), data, "churned")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["2 stops", "non-stop", "1 stop"], ["non-stop", "1 stop", "2 stops"]),
        (["High", "low", "Medium"], ["low", "Medium", "High"]),
        (["1 stop", "Unknown", "non-stop", "2 stops"], ["non-stop", "1 stop", "2 stops"]),
        (["Model 3", "Model 5", "Model 7"], None),   # a number inside a name is not an order
        (["Delhi", "Mumbai", "Pune"], None),
    ],
)
def test_find_order(values: list[str], expected: list[str] | None) -> None:
    assert find_order(values) == expected


def test_encoding_per_column(recipe) -> None:
    actions = {s.column: s.action for s in recipe.steps}
    assert actions == {
        "customer_id": "drop",
        "city": "one_hot",
        "gender": "label",
        "plan": "ordinal",
        "product": "target_ordinal",
        "spend": "cap_outliers",
    }
    assert recipe.task == "classification" and recipe.balance == "smote"


def test_test_rows_stay_real(data: pd.DataFrame, recipe) -> None:
    prepared = RecipeBuilder().build(data, recipe)
    train_counts, test_counts = np.bincount(prepared.train["churned"]), np.bincount(prepared.test["churned"])
    assert train_counts[0] == train_counts[1]                          # training rows balanced
    assert test_counts.sum() == round(N * recipe.test_size)            # no rows added to test
    assert test_counts[1] < test_counts[0]                             # test keeps the real imbalance


def test_caps_learned_from_training_rows(data: pd.DataFrame, recipe) -> None:
    prepared = RecipeBuilder().build(data, recipe)
    capper = prepared.transformer.named_transformers_["spend"][-1]
    assert prepared.train["spend"].max() <= capper.upper_[0] + 1e-9
    assert data["spend"].max() > capper.upper_[0]                      # the extreme values were capped
