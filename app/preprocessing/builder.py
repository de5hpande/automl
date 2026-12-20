"""RecipeBuilder: turns an approved Recipe into fitted scikit-learn steps and prepared data.

Order, so nothing from the test rows leaks into training:
    1. split train / test (stratified for classification)
    2. fit every encoder / capper on the TRAIN rows only, transform both
    3. balance classes on the TRAIN rows only (test rows stay real)
The fitted ColumnTransformer is kept, so model training (later) and predictions reuse it.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

from app.core.exceptions import PreprocessingError
from app.preprocessing.recipe import ColumnStep, Recipe


class IqrCapper(BaseEstimator, TransformerMixin):
    """Clips numbers to the IQR fences (Q1 - 1.5*IQR, Q3 + 1.5*IQR) learned in fit."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> "IqrCapper":
        frame = pd.DataFrame(X)
        q1, q3 = frame.quantile(0.25), frame.quantile(0.75)
        self.lower_ = (q1 - self.factor * (q3 - q1)).to_numpy()
        self.upper_ = (q3 + self.factor * (q3 - q1)).to_numpy()
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_in_


class RankEncoder(BaseEstimator, TransformerMixin):
    """Replaces each category by a number learned from the training rows.

    by="target":    rank by average target (0 = lowest), i.e. target-guided ordinal encoding
    by="frequency": share of rows with that category
    A category not seen in training becomes -1.
    """

    def __init__(self, by: str = "target") -> None:
        self.by = by

    def fit(self, X: Any, y: Any = None) -> "RankEncoder":
        frame = pd.DataFrame(X).astype(str)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.maps_: list[dict[str, float]] = []
        for column in frame.columns:
            if self.by == "target":
                means = pd.Series(np.asarray(y, dtype=float), index=frame.index).groupby(frame[column]).mean()
                self.maps_.append({cat: float(rank) for rank, cat in enumerate(means.sort_values().index)})
            else:
                self.maps_.append({cat: float(s) for cat, s in frame[column].value_counts(normalize=True).items()})
        return self

    def transform(self, X: Any) -> np.ndarray:
        frame = pd.DataFrame(X).astype(str)
        return np.column_stack(
            [frame[c].map(m).fillna(-1).to_numpy(dtype=float) for c, m in zip(frame.columns, self.maps_)]
        )

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_in_


@dataclass
class PreparedData:
    """Model-ready data plus the fitted steps that produced it."""

    train: pd.DataFrame                     # encoded features + target, after balancing
    test: pd.DataFrame                      # encoded features + target, real rows only
    transformer: ColumnTransformer          # fitted on training rows; reused for predictions
    target_encoder: LabelEncoder | None     # classification: class name <-> number
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    train_real: pd.DataFrame | None = None  # training rows BEFORE balancing (model comparison uses these)


class RecipeBuilder:
    """Fits a Recipe on a DataFrame (see module docstring for the order)."""

    def build(self, df: pd.DataFrame, recipe: Recipe) -> PreparedData:
        if recipe.target not in df.columns:
            raise PreprocessingError(f"Target column '{recipe.target}' is not in the data")
        unknown = [s.column for s in recipe.steps if s.column not in df.columns]
        if unknown:
            raise PreprocessingError(f"Column(s) not in the data: {', '.join(unknown)}")
        data = df[df[recipe.target].notna()]
        X, y = self._features(data, recipe), data[recipe.target]

        stratify = y if recipe.task == "classification" and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=recipe.test_size, random_state=recipe.seed, stratify=stratify
        )
        target_encoder = LabelEncoder().fit(y.astype(str)) if recipe.task == "classification" else None
        if target_encoder is not None:
            y_train_n, y_test_n = target_encoder.transform(y_train.astype(str)), target_encoder.transform(y_test.astype(str))
        else:
            y_train_n, y_test_n = y_train.to_numpy(dtype=float), y_test.to_numpy(dtype=float)

        transformer = self._transformer(recipe)
        train = transformer.fit_transform(X_train, y_train_n)  # learned from TRAINING rows only
        test = transformer.transform(X_test)
        rows_before = len(train)
        train_real = train.reset_index(drop=True).assign(**{recipe.target: y_train_n})
        train, y_train_n = self._balance(recipe, train, y_train_n)

        train = train.reset_index(drop=True).assign(**{recipe.target: y_train_n})
        test = test.reset_index(drop=True).assign(**{recipe.target: y_test_n})
        added = len(train) - rows_before
        summary = (
            f"Prepared {len(train):,} training and {len(test):,} test rows, {train.shape[1] - 1} model columns"
            + (f"; added {added:,} balancing rows to training" if added else "")
        )
        details = {
            "train_rows": len(train),
            "test_rows": len(test),
            "features": [str(c) for c in train.columns[:-1]],
            "balance": recipe.balance,
            "added_rows": added,
            "classes": [str(c) for c in target_encoder.classes_] if target_encoder is not None else None,
        }
        return PreparedData(train, test, transformer, target_encoder, summary, details, train_real)

    # ------------------------------------------------------------------
    @staticmethod
    def _features(data: pd.DataFrame, recipe: Recipe) -> pd.DataFrame:
        """Only the columns the recipe uses; true/false as 1/0, categories as plain text."""
        X = data[[s.column for s in recipe.steps if s.action != "drop"]].copy()
        for step in recipe.steps:
            if step.action == "drop":
                continue
            column = X[step.column]
            if step.action in ("keep", "cap_outliers"):
                if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
                    X[step.column] = pd.to_numeric(column.astype(object), errors="coerce").astype(float)
            else:
                X[step.column] = column.astype(object).map(lambda v: str(v) if pd.notna(v) else np.nan)
                if step.action == "ordinal":  # a value outside the order ('Unknown') counts as missing
                    X[step.column] = X[step.column].where(X[step.column].isin(step.order or []), np.nan)
        return X

    @staticmethod
    def _transformer(recipe: Recipe) -> ColumnTransformer:
        """One sklearn step per column; missing values are filled from what training rows say."""
        unknown = {"handle_unknown": "use_encoded_value", "unknown_value": -1}

        def build(step: ColumnStep) -> Pipeline:
            number = SimpleImputer(strategy="median")
            common = SimpleImputer(strategy="most_frequent")
            as_missing = SimpleImputer(strategy="constant", fill_value="Missing")
            match step.action:
                case "keep":
                    return make_pipeline(number)
                case "cap_outliers":
                    return make_pipeline(number, IqrCapper())
                case "label":
                    return make_pipeline(common, OrdinalEncoder(**unknown))
                case "ordinal":
                    return make_pipeline(common, OrdinalEncoder(categories=[step.order or []], **unknown))
                case "one_hot":
                    return make_pipeline(as_missing, OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                case "target_ordinal":
                    return make_pipeline(as_missing, RankEncoder(by="target"))
                case "frequency":
                    return make_pipeline(as_missing, RankEncoder(by="frequency"))
            raise PreprocessingError(f"Unknown action '{step.action}' for '{step.column}'")

        for step in recipe.steps:
            if step.action == "ordinal" and not step.order:
                raise PreprocessingError(f"Ordinal encoding of '{step.column}' needs the order of its values")
        parts = [(s.column, build(s), [s.column]) for s in recipe.steps if s.action != "drop"]
        if not parts:
            raise PreprocessingError("Every column is left out; there is nothing to train on")
        return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")

    @staticmethod
    def _balance(recipe: Recipe, X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
        """Oversample the small class in TRAINING rows only ('class_weight' is a model setting: no rows change)."""
        if recipe.balance not in ("smote", "random_over") or recipe.task != "classification":
            return X, y
        from imblearn.over_sampling import SMOTE, RandomOverSampler

        smallest = int(np.bincount(y).min())
        if recipe.balance == "smote" and smallest >= 2:
            sampler = SMOTE(k_neighbors=min(5, smallest - 1), random_state=recipe.seed)
        else:
            sampler = RandomOverSampler(random_state=recipe.seed)
        X_res, y_res = sampler.fit_resample(X, y)
        return pd.DataFrame(X_res, columns=X.columns), np.asarray(y_res)


# ----------------------------------------------------------------------
# Manual check:  python app/preprocessing/builder.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.preprocessing.planner import RuleRecipePlanner
    from app.services.profiling_service import ProfilingService
    from app.tools.registry import tool_registry

    tool_registry.discover()
    rng = np.random.default_rng(0)
    n = 400
    data = pd.DataFrame({
        "city": rng.choice(["Delhi", "Mumbai", "Pune", "Chennai"], n),
        "gender": rng.choice(["Female", "Male"], n),
        "plan": rng.choice(["basic", "standard", "premium"], n),
        "product": rng.choice([f"P{i}" for i in range(40)], n),
        "spend": np.append(rng.normal(100, 20, n - 5), [900, 950, 1000, 1200, 1500]),
        "churned": rng.choice(["No", "Yes"], n, p=[0.93, 0.07]),
    })
    recipe = RuleRecipePlanner().plan(ProfilingService().profile(data, "demo.csv"), data, "churned")
    prepared = RecipeBuilder().build(data, recipe)
    print(prepared.summary)
    print("classes:", prepared.details["classes"], "| train class counts:", np.bincount(prepared.train["churned"]),
          "| test class counts:", np.bincount(prepared.test["churned"]))
    print("spend max: raw", data["spend"].max(), "-> capped", round(prepared.train["spend"].max(), 1))
    print(prepared.train.head().round(2).to_string())
