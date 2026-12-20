"""Trainer: compare all candidates, keep the best, score it ONCE on the test rows.

    1. lineup     models suited to the problem type and data size (zoo.py)
    2. compare    cross-validation on training rows only (comparer.py)
    3. pick       best score; an overfitting winner gives way to a steadier model scoring about the same
    4. final fit  the winner's best settings are refit on all training rows (done by the search)
    5. test       one score on rows no model has seen, plus chart data for the UI
The saved model is a scikit-learn Pipeline (fitted preprocessing recipe + model): cleaned data in,
predictions out.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, precision_score, r2_score,
    recall_score, roc_auc_score, roc_curve, root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from app.core.exceptions import TrainingError
from app.preprocessing.recipe import Recipe
from app.training.comparer import ModelComparer, ModelScore, Progress
from app.training.metrics import MetricChoice, choose_metric
from app.training.zoo import LARGE_ROWS, ModelLineup, lineup

CHART_POINTS = 200   # actual-vs-predicted points / ROC points sent to the UI
WEAK_R2 = 0.10       # regression: explains under 10% of the differences
WEAK_AUC = 0.60      # binary: 0.5 is a coin flip
WEAK_LIFT = 0.02     # multi-class: accuracy within 2 points of always guessing the biggest class


@dataclass
class TrainingResult:
    target: str
    task: str
    metric: MetricChoice
    leaderboard: list[ModelScore]
    best: ModelScore
    reason: str                     # why this model, in plain words
    test: dict[str, Any]            # test scores + chart data (confusion, ROC, thresholds, actual vs predicted)
    pipeline: Pipeline              # preprocessing recipe + best model
    skipped: list[tuple[str, str]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe results for the UI (no fitted objects)."""
        board = [{k: v for k, v in asdict(s).items() if k != "estimator"} for s in self.leaderboard]
        return {"target": self.target, "task": self.task, "best": self.best.name, "reason": self.reason,
                "metric": {k: v for k, v in asdict(self.metric).items() if k != "scoring"},
                "leaderboard": board, "test": self.test,
                "skipped": [{"model": m, "reason": r} for m, r in self.skipped], **self.details}


class Trainer:
    def __init__(self, comparer: ModelComparer | None = None, only: set[str] | None = None) -> None:
        self._comparer = comparer or ModelComparer()
        self._only = only   # compare only these model names (e.g. "train only Random Forest")

    def plan(self, recipe: Recipe, train: pd.DataFrame, classes: list[str] | None,
             only: set[str] | None = None) -> tuple[ModelLineup, MetricChoice, int]:
        """What would be compared (shown to the user before training starts)."""
        y = train[recipe.target]
        counts = np.bincount(y.astype(int)).tolist() if recipe.task == "classification" else None
        found = lineup(recipe.task, len(train), train.shape[1] - 1, recipe.balance, counts, recipe.seed)
        if only or self._only:
            found.candidates = [c for c in found.candidates if c.name in (only or self._only)]
        metric = choose_metric(recipe.task, len(classes or []), recipe.balance)
        return found, metric, 3 if len(train) > LARGE_ROWS else 5

    def train(self, train: pd.DataFrame, test: pd.DataFrame, recipe: Recipe, transformer: Any,
              classes: list[str] | None = None, progress: Progress | None = None,
              only: set[str] | None = None) -> TrainingResult:
        """`train` holds REAL training rows (before balancing); balancing happens inside each fold."""
        found, metric, folds = self.plan(recipe, train, classes, only)
        if not found.candidates:
            raise TrainingError("No models were selected to train")
        X, y = train.drop(columns=[recipe.target]), train[recipe.target]
        X_test, y_test = test.drop(columns=[recipe.target]), test[recipe.target]
        if recipe.task == "classification":
            y, y_test = y.astype(int), y_test.astype(int)

        board = self._comparer.compare(X, y, recipe.task, found.candidates, metric, folds, recipe.balance,
                                       recipe.seed, progress)
        if all(s.error for s in board):
            raise TrainingError("Every model failed to train: " + "; ".join(f"{s.name}: {s.error}" for s in board))
        best, reason = self._pick(board, metric)
        model = best.estimator
        if "balance" in getattr(model, "named_steps", {}):   # the sampler only matters while fitting
            model = model.named_steps["model"]
        report = self._evaluate(model, X_test, y_test, recipe.task, classes)
        return TrainingResult(
            recipe.target, recipe.task, metric, board, best, reason, report,
            Pipeline([("prep", transformer), ("model", model)]), found.skipped,
            {"folds": folds, "train_rows": len(X), "test_rows": len(X_test), "classes": classes,
             "warning": self._weak(report, recipe.task, y_test, recipe.target)},
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _pick(board: list[ModelScore], metric: MetricChoice) -> tuple[ModelScore, str]:
        """Best score; if the winner overfits and a steadier model is within one spread, take that one."""
        ok = [s for s in board if not s.error]
        best = ok[0]
        steadier = next((s for s in ok[1:] if not s.overfit and abs(s.score - best.score) <= best.spread), None)
        if best.overfit and steadier:
            return steadier, (f"{steadier.name} scored almost the same as {best.name} "
                              f"({metric.label} {_num(steadier.score, metric)} vs {_num(best.score, metric)}), "
                              f"but {best.name} learned the training rows far better than new rows, "
                              f"so {steadier.name} should hold up better on new data")
        runner = f"; next best: {ok[1].name} ({_num(ok[1].score, metric)})" if len(ok) > 1 else ""
        return best, (f"{best.name} had the best {metric.label} on rows it was not trained on "
                      f"({_num(best.score, metric)} ± {_num(best.spread, metric)}){runner}")

    @staticmethod
    def _weak(report: dict[str, Any], task: str, y_test: pd.Series, target: str) -> str | None:
        """Say so when even the best model is barely better than guessing."""
        hint = (f"The columns may simply not hold much information about {target}; more or different data "
                f"would help more than another model.")
        if task == "regression" and report["r2"] < WEAK_R2:
            return f"Even the best model explains only {max(report['r2'], 0):.0%} of the differences in {target}. {hint}"
        if "auc" in report and report["auc"] < WEAK_AUC:
            return (f"The best model is barely better than guessing (ROC-AUC {report['auc']:.2f}; "
                    f"0.5 is a coin flip). {hint}")
        if task == "classification" and "auc" not in report:
            biggest = float(y_test.value_counts(normalize=True).max())
            if report["accuracy"] <= biggest + WEAK_LIFT:
                return (f"The best model is right {report['accuracy']:.0%} of the time, about the same as always "
                        f"guessing the most common class ({biggest:.0%}). {hint}")
        return None

    @staticmethod
    def _evaluate(model: Any, X: pd.DataFrame, y: pd.Series, task: str, classes: list[str] | None) -> dict[str, Any]:
        predicted = model.predict(X)
        if task == "regression":
            pick = np.random.default_rng(0).choice(len(y), size=min(CHART_POINTS, len(y)), replace=False)
            return {"rmse": float(root_mean_squared_error(y, predicted)),
                    "mae": float(mean_absolute_error(y, predicted)), "r2": float(r2_score(y, predicted)),
                    "actual_vs_predicted": [[float(y.iloc[i]), float(predicted[i])] for i in sorted(pick)]}

        binary = len(classes or []) == 2
        average = "binary" if binary else "macro"
        report: dict[str, Any] = {
            "accuracy": float(accuracy_score(y, predicted)),
            "precision": float(precision_score(y, predicted, average=average, zero_division=0)),
            "recall": float(recall_score(y, predicted, average=average, zero_division=0)),
            "f1": float(f1_score(y, predicted, average=average, zero_division=0)),
            "classes": classes, "confusion": confusion_matrix(y, predicted).tolist(),
        }
        if not binary:
            return report
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X)[:, 1]
            report["thresholds"] = [   # for the UI's decision-threshold slider
                {"threshold": t, **_at_threshold(y, scores >= t)} for t in np.round(np.arange(0.05, 0.96, 0.05), 2)
            ]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X)
        else:
            return report
        fpr, tpr, _ = roc_curve(y, scores)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(CHART_POINTS, len(fpr))).astype(int))
        report |= {"auc": float(roc_auc_score(y, scores)), "roc": [[float(fpr[i]), float(tpr[i])] for i in keep]}
        return report


def _at_threshold(y: pd.Series, flagged: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, flagged.astype(int), labels=[0, 1]).ravel()
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0}


def _num(value: float, metric: MetricChoice) -> str:
    return f"{value:,.0f}" if metric.key in ("rmse", "mae") and abs(value) >= 100 else f"{value:.3f}"


# ----------------------------------------------------------------------
# Manual check:  python app/training/trainer.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from app.preprocessing.builder import RecipeBuilder
    from app.preprocessing.planner import RuleRecipePlanner
    from app.services.profiling_service import ProfilingService
    from app.tools.registry import tool_registry
    from app.training.explain import describe_result, explain_plan

    tool_registry.discover()
    rng = np.random.default_rng(0)
    n = 1_500
    size = rng.uniform(40, 200, n)
    city = rng.choice(["Delhi", "Mumbai", "Pune"], n)
    demo = pd.DataFrame({
        "size": size, "rooms": rng.integers(1, 5, n), "city": city,
        "price": 3_000 * size + 50_000 * (city == "Mumbai") + rng.normal(0, 40_000, n),
        "left": np.where(rng.random(n) < 0.08 + 0.4 * (size < 60), "Yes", "No"),   # imbalanced
    })

    def show(stage: str, name: str, position: int, total: int, score: ModelScore | None) -> None:
        if stage == "started":
            print(f"  [{position}/{total}] {name} ...", end="", flush=True)
        else:
            print(f" {'failed: ' + str(score.error) if score.error else f'{score.score:,.3f}'} ({score.seconds}s)")

    for target, drop in [("price", "left"), ("left", "price")]:
        data = demo.drop(columns=[drop])
        recipe = RuleRecipePlanner().plan(ProfilingService().profile(data, "demo.csv"), data, target)
        prepared = RecipeBuilder().build(data, recipe)
        classes = prepared.details["classes"]
        trainer = Trainer()
        found, metric, folds = trainer.plan(recipe, prepared.train_real, classes)
        print("\n" + "=" * 70 + f"\nbalance: {recipe.balance}\n")
        print(explain_plan(target, recipe.task, found, metric, folds, len(prepared.train_real), len(prepared.test)))
        print()
        result = trainer.train(prepared.train_real, prepared.test, recipe, prepared.transformer, classes, show)
        print("\n" + describe_result(result))
        raw = data.drop(columns=[target]).head(3)
        print("\nsaved pipeline predicts from cleaned rows:", result.pipeline.predict(raw).round(1).tolist())
