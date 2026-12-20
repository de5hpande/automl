"""Model candidates per problem type, chosen by rules from the data (never by name from the UI).

Regression (target is a number):
    Simple / Multiple / Polynomial Linear Regression, Ridge, Lasso, Elastic Net, SVR, KNN,
    Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM
Classification (target is a category):
    Logistic Regression, SVC, KNN, Naive Bayes, Decision Tree, Random Forest, AdaBoost,
    Gradient Boosting, XGBoost, LightGBM

Size rules keep the comparison fast: slow models are left out on big data (with the reason
shown to the user) and search grids shrink. Models that need scaled numbers get a scaler in
their own pipeline, so the scaler is learned inside each cross-validation fold.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.preprocessing.recipe import Balance, Task

LARGE_ROWS = 50_000       # above this: one setting per model, 3 folds, histogram gradient boosting
SVM_MAX_ROWS = 20_000     # SVM training time grows with rows squared
KNN_MAX_ROWS = 100_000    # KNN compares every row with every other row when predicting
POLY_MAX_COLUMNS = 60     # degree 2 on 60 columns already makes 1,890 columns


@dataclass
class Candidate:
    """One model to try, its search grid, and why it is in the list (shown to the user)."""

    name: str
    make: Callable[[], BaseEstimator]
    grid: dict[str, list[Any]]
    why: str


@dataclass
class ModelLineup:
    """The models to compare, plus the ones left out and why."""

    candidates: list[Candidate]
    skipped: list[tuple[str, str]] = field(default_factory=list)   # (model, reason)


class OneColumnLinear(BaseEstimator, RegressorMixin):
    """Simple linear regression: one straight line on the column most linked to the target.

    The column is chosen inside fit, so in cross-validation it is chosen from training folds only.
    """

    def fit(self, X: Any, y: Any) -> "OneColumnLinear":
        values, target = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        links = [abs(np.corrcoef(values[:, j], target)[0, 1]) if values[:, j].std() > 0 else 0.0
                 for j in range(values.shape[1])]
        self.column_ = int(np.nanargmax(np.nan_to_num(links)))
        names = getattr(X, "columns", None)
        self.column_name_ = str(names[self.column_]) if names is not None else str(self.column_)
        self.line_ = LinearRegression().fit(values[:, [self.column_]], target)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.line_.predict(np.asarray(X, dtype=float)[:, [self.column_]])


def to_array(X: Any) -> np.ndarray:
    """Plain numbers for XGBoost / LightGBM (they refuse column names with characters like '[' or ':')."""
    return np.asarray(X, dtype=float)


def _scaled(model: BaseEstimator) -> Pipeline:
    return make_pipeline(StandardScaler(), model)


def _scaled_target(model: BaseEstimator) -> TransformedTargetRegressor:
    """Scale columns AND the target, so penalty settings mean the same on any price/size scale."""
    return TransformedTargetRegressor(regressor=_scaled(model), transformer=StandardScaler())


def _plain(model: BaseEstimator) -> Pipeline:
    return make_pipeline(FunctionTransformer(to_array), model)


def lineup(task: Task, rows: int, columns: int, balance: Balance,
           class_counts: list[int] | None = None, seed: int = 42) -> ModelLineup:
    """Pick the models for this problem type and data size."""
    large = rows > LARGE_ROWS
    found = _regression(rows, seed) if task == "regression" else _classification(balance, class_counts, seed)
    skipped: list[tuple[str, str]] = []

    def leave_out(names: set[str], reason: str) -> None:
        nonlocal found
        skipped.extend((c.name, reason) for c in found if c.name in names)
        found = [c for c in found if c.name not in names]

    if rows > SVM_MAX_ROWS:
        leave_out({"SVR", "SVC"}, f"more than {SVM_MAX_ROWS:,} rows makes it very slow")
    if rows > KNN_MAX_ROWS:
        leave_out({"KNN"}, f"more than {KNN_MAX_ROWS:,} rows makes predictions very slow")
    if columns > POLY_MAX_COLUMNS:
        leave_out({"Polynomial Regression"}, f"{columns} columns would become {columns * (columns + 3) // 2:,}")
    if large:  # one setting per model keeps big data fast
        found = [Candidate(c.name, c.make, {k: v[:1] for k, v in c.grid.items()}, c.why) for c in found]
    return ModelLineup(found, skipped)


# ----------------------------------------------------------------------
# Regression
# ----------------------------------------------------------------------
def _regression(rows: int, seed: int) -> list[Candidate]:
    large = rows > LARGE_ROWS
    trees = {"n_estimators": 100 if large else 200, "n_jobs": 1, "random_state": seed}
    boost = {"n_estimators": 300, "n_jobs": 1, "random_state": seed}
    return [
        Candidate("Simple Linear Regression", OneColumnLinear, {},
                  "One straight line on the single column most linked to the target: the simplest baseline"),
        Candidate("Multiple Linear Regression", LinearRegression, {},
                  "A straight-line formula that uses every column together"),
        Candidate("Polynomial Regression",
                  lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), LinearRegression()),
                  {}, "Adds squared and combined columns, so the formula can bend (degree 2)"),
        Candidate("Ridge", lambda: _scaled(Ridge()), {"ridge__alpha": [0.1, 1.0, 10.0]},
                  "Linear formula that keeps every weight small, steadier when columns overlap"),
        Candidate("Lasso", lambda: _scaled_target(Lasso(max_iter=20_000)),
                  {"regressor__lasso__alpha": [0.001, 0.01, 0.1]},
                  "Linear formula that can switch off unhelpful columns completely"),
        Candidate("Elastic Net", lambda: _scaled_target(ElasticNet(l1_ratio=0.5, max_iter=20_000)),
                  {"regressor__elasticnet__alpha": [0.001, 0.01, 0.1]},
                  "A mix of Ridge and Lasso"),
        Candidate("SVR", lambda: _scaled_target(SVR()), {"regressor__svr__C": [1.0, 10.0]},
                  "Support vector regression: fits a smooth curve and ignores small errors"),
        Candidate("KNN", lambda: _scaled(KNeighborsRegressor()), {"kneighborsregressor__n_neighbors": [5, 15]},
                  "Predicts from the most similar rows in the training data"),
        Candidate("Decision Tree", lambda: DecisionTreeRegressor(random_state=seed),
                  {"max_depth": [8, None], "min_samples_leaf": [1, 5]},
                  "A flowchart of yes/no questions about the columns; easy to read"),
        Candidate("Random Forest", lambda: RandomForestRegressor(**trees),
                  {"max_depth": [None, 16], "min_samples_leaf": [1, 3]},
                  "Many decision trees averaged: handles non-linear patterns and mixed columns"),
        Candidate("AdaBoost", lambda: AdaBoostRegressor(random_state=seed),
                  {"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
                  "Small trees added one by one, each focusing on the rows the last ones got wrong"),
        Candidate("Gradient Boosting",
                  (lambda: HistGradientBoostingRegressor(random_state=seed)) if large
                  else (lambda: GradientBoostingRegressor(random_state=seed)),
                  {"learning_rate": [0.05, 0.1]} if large else {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
                  "Trees built one after another, each fixing the last one's errors"),
        Candidate("XGBoost", lambda: _plain(_xgboost(regression=True, **boost)),
                  {"xgbregressor__max_depth": [4, 6], "xgbregressor__learning_rate": [0.05, 0.1]},
                  "A fast, regularised gradient boosting library; often the most accurate on tables"),
        Candidate("LightGBM", lambda: _plain(_lightgbm(regression=True, **boost)),
                  {"lgbmregressor__num_leaves": [31, 63], "lgbmregressor__learning_rate": [0.05, 0.1]},
                  "Gradient boosting that grows trees leaf by leaf; very fast on large data"),
    ]


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------
def _classification(balance: Balance, class_counts: list[int] | None, seed: int) -> list[Candidate]:
    rows = sum(class_counts or [0])
    large = rows > LARGE_ROWS
    weight = "balanced" if balance == "class_weight" else None
    counts = class_counts or []
    pos_weight = counts[0] / counts[1] if weight and len(counts) == 2 and counts[1] else 1.0
    trees = {"n_estimators": 100 if large else 200, "n_jobs": 1, "random_state": seed, "class_weight": weight}
    boost = {"n_estimators": 300, "n_jobs": 1, "random_state": seed}
    return [
        Candidate("Logistic Regression", lambda: _scaled(LogisticRegression(max_iter=2_000, class_weight=weight)),
                  {"logisticregression__alpha": [0.1, 1.0, 10.0]},   # penalty strength (1/C)
                  "Weighs each column for or against a class; simple and easy to explain"),
        Candidate("SVC", lambda: _scaled(SVC(class_weight=weight, random_state=seed)), {"svc__C": [1.0, 10.0]},
                  "Support vector classifier: draws the widest possible border between classes"),
        Candidate("KNN", lambda: _scaled(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 15]},
                  "Takes the class of the most similar rows in the training data"),
        Candidate("Naive Bayes", GaussianNB, {"var_smoothing": [1e-9, 1e-6]},
                  "Probability-based and very fast; assumes columns act independently"),
        Candidate("Decision Tree", lambda: DecisionTreeClassifier(class_weight=weight, random_state=seed),
                  {"max_depth": [8, None], "min_samples_leaf": [1, 5]},
                  "A flowchart of yes/no questions about the columns; easy to read"),
        Candidate("Random Forest", lambda: RandomForestClassifier(**trees),
                  {"max_depth": [None, 16], "min_samples_leaf": [1, 3]},
                  "Many decision trees voting: handles non-linear patterns and mixed columns"),
        Candidate("AdaBoost", lambda: AdaBoostClassifier(random_state=seed),
                  {"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
                  "Small trees added one by one, each focusing on the rows the last ones got wrong"),
        Candidate("Gradient Boosting",
                  (lambda: HistGradientBoostingClassifier(class_weight=weight, random_state=seed)) if large
                  else (lambda: GradientBoostingClassifier(random_state=seed)),
                  {"learning_rate": [0.05, 0.1]} if large else {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
                  "Trees built one after another, each fixing the last one's errors"),
        Candidate("XGBoost", lambda: _plain(_xgboost(regression=False, scale_pos_weight=pos_weight, **boost)),
                  {"xgbclassifier__max_depth": [4, 6], "xgbclassifier__learning_rate": [0.05, 0.1]},
                  "A fast, regularised gradient boosting library; often the most accurate on tables"),
        Candidate("LightGBM", lambda: _plain(_lightgbm(regression=False, class_weight=weight, **boost)),
                  {"lgbmclassifier__num_leaves": [31, 63], "lgbmclassifier__learning_rate": [0.05, 0.1]},
                  "Gradient boosting that grows trees leaf by leaf; very fast on large data"),
    ]


def _xgboost(regression: bool, **settings: Any) -> BaseEstimator:
    from xgboost import XGBClassifier, XGBRegressor

    return (XGBRegressor if regression else XGBClassifier)(verbosity=0, **settings)


def _lightgbm(regression: bool, **settings: Any) -> BaseEstimator:
    from lightgbm import LGBMClassifier, LGBMRegressor

    return (LGBMRegressor if regression else LGBMClassifier)(verbose=-1, **settings)


# ----------------------------------------------------------------------
# Manual check:  python app/training/zoo.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    for task, rows, cols, counts in [("regression", 8_368, 39, None), ("classification", 800, 12, [400, 400]),
                                     ("regression", 250_000, 80, None)]:
        found = lineup(task, rows, cols, "none", counts)
        print(f"\n{task}, {rows:,} rows, {cols} columns -> {len(found.candidates)} models")
        for c in found.candidates:
            print(f"  {c.name:<27} settings to try: {max(1, int(np.prod([len(v) for v in c.grid.values()])))}")
        for name, reason in found.skipped:
            print(f"  (left out) {name}: {reason}")
