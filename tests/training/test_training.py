"""Model training: right models per problem type, no test rows in selection, honest results.

Run:  python -m pytest tests/training -q
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from app.preprocessing.builder import RecipeBuilder
from app.preprocessing.planner import RuleRecipePlanner
from app.services.profiling_service import ProfilingService
from app.tools.registry import tool_registry
from app.training.comparer import ModelComparer
from app.training.explain import describe_result
from app.training.metrics import choose_metric
from app.training.store import TrainingStore
from app.training.trainer import Trainer
from app.training.zoo import Candidate, lineup

N = 600
FAST = {"Multiple Linear Regression", "Ridge", "Decision Tree", "Logistic Regression", "Naive Bayes"}


def _data(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    size = rng.uniform(40, 200, N)
    city = rng.choice(["Delhi", "Mumbai", "Pune"], N)
    return pd.DataFrame({
        "size": size, "rooms": rng.integers(1, 5, N), "city": city,
        "price": 3_000 * size + 50_000 * (city == "Mumbai") + rng.normal(0, 20_000, N),
        "left": np.where(size < 70, "Yes", "No"),           # learnable, about 18% 'Yes'
        "coin": rng.choice(["heads", "tails"], N),          # pure noise
        "tier": rng.choice(["gold", "silver", "bronze"], N),
    })


def _prepare(data: pd.DataFrame, target: str, balance: str | None = None):
    tool_registry.discover()
    features = data[["size", "rooms", "city", target]]
    recipe = RuleRecipePlanner().plan(ProfilingService().profile(features, "t.csv"), features, target)
    if balance:
        recipe = recipe.model_copy(update={"balance": balance})
    return features, recipe, RecipeBuilder().build(features, recipe)


# ----------------------------------------------------------------------
# Which models, which metric
# ----------------------------------------------------------------------
def test_models_follow_the_problem_type():
    regression = {c.name for c in lineup("regression", 5_000, 20, "none").candidates}
    classification = {c.name for c in lineup("classification", 5_000, 20, "none", [2_500, 2_500]).candidates}
    assert {"Simple Linear Regression", "Polynomial Regression", "Lasso", "Elastic Net", "SVR"} <= regression
    assert {"Logistic Regression", "SVC", "Naive Bayes"} <= classification
    assert not {"Naive Bayes", "SVC", "Logistic Regression"} & regression
    assert not {"Lasso", "SVR", "Polynomial Regression"} & classification
    both = {"KNN", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"}
    assert both <= regression and both <= classification


def test_slow_models_left_out_on_big_data_with_a_reason():
    found = lineup("regression", 250_000, 80, "none")
    left_out = dict(found.skipped)
    assert {"SVR", "KNN", "Polynomial Regression"} == set(left_out)
    assert all(reason for reason in left_out.values())
    assert all(len(values) == 1 for c in found.candidates for values in c.grid.values())


@pytest.mark.parametrize(("task", "classes", "key"),
                         [("regression", 0, "rmse"), ("classification", 2, "f1"), ("classification", 3, "f1_macro")])
def test_metric_follows_the_problem_type(task, classes, key):
    assert choose_metric(task, classes, "none").key == key


# ----------------------------------------------------------------------
# Safety: test rows, balancing, failures
# ----------------------------------------------------------------------
class SpyComparer(ModelComparer):
    def compare(self, X, y, *args, **kwargs):
        self.rows = len(X)
        return super().compare(X, y, *args, **kwargs)


def test_test_rows_never_used_to_choose_the_model():
    _, recipe, prepared = _prepare(_data(), "price")
    spy = SpyComparer()
    result = Trainer(spy, only=FAST).train(prepared.train_real, prepared.test, recipe, prepared.transformer)
    assert spy.rows == len(prepared.train_real)
    assert result.details["test_rows"] == len(prepared.test)


def test_smote_runs_inside_folds_and_not_in_the_saved_model():
    _, recipe, prepared = _prepare(_data(), "left", balance="smote")
    assert len(prepared.train) > len(prepared.train_real)            # prepared copy was oversampled
    result = Trainer(only={"Logistic Regression"}).train(
        prepared.train_real, prepared.test, recipe, prepared.transformer, prepared.details["classes"])
    assert "balance" in result.best.estimator.named_steps                # sampler lives inside the CV pipeline
    assert "balance" not in result.pipeline.named_steps["model"].get_params()   # predictions never resample


def test_one_failing_model_does_not_stop_the_others():
    _, recipe, prepared = _prepare(_data(), "price")

    class Broken(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            raise ValueError("boom")

    X, y = prepared.train_real.drop(columns=["price"]), prepared.train_real["price"]
    good = lineup("regression", len(X), X.shape[1], "none").candidates[1]   # Multiple Linear Regression
    board = ModelComparer().compare(X, y, "regression", [Candidate("Broken", Broken, {}, "test"), good],
                                    choose_metric("regression", 0, "none"), 3, "none")
    assert board[0].name == good.name and board[0].error is None
    assert board[-1].name == "Broken" and "boom" in board[-1].error


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------
@pytest.mark.parametrize("target", ["price", "left", "tier"])
def test_saved_pipeline_predicts_from_cleaned_rows(target, tmp_path):
    data, recipe, prepared = _prepare(_data(), target)
    classes = prepared.details["classes"]
    result = Trainer(only=FAST).train(prepared.train_real, prepared.test, recipe, prepared.transformer, classes)
    predictions = result.pipeline.predict(data.drop(columns=[target]).head(5))
    assert len(predictions) == 5
    saved = TrainingStore(tmp_path).save("s1", result, prepared.target_encoder)
    assert json.loads((tmp_path / "sessions/s1/training/results.json").read_text())["best"] == saved["best"]
    assert (tmp_path / "sessions/s1/training/model.joblib").exists()


def test_learnable_target_scores_well_and_has_no_warning():
    _, recipe, prepared = _prepare(_data(), "left")
    result = Trainer(only=FAST).train(prepared.train_real, prepared.test, recipe, prepared.transformer,
                                      prepared.details["classes"])
    assert result.test["f1"] > 0.9 and result.details["warning"] is None
    assert {"roc", "auc", "thresholds", "confusion"} <= set(result.test)


def test_unpredictable_target_is_called_out():
    _, recipe, prepared = _prepare(_data(), "coin")
    result = Trainer(only=FAST).train(prepared.train_real, prepared.test, recipe, prepared.transformer,
                                      prepared.details["classes"])
    assert result.details["warning"] and "coin flip" in result.details["warning"]
    assert "Heads-up" in describe_result(result)
