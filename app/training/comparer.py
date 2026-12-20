"""ModelComparer: scores every candidate with cross-validation on the TRAINING rows only.

Test rows are never used here (choosing on the test set would make its score look better than
it is). Each model's few settings are searched with folds run in parallel (n_jobs=-1).
SMOTE / oversampling, when the recipe asks for it, runs inside each fold, so every validation
fold holds only real rows. One failing model is reported and skipped; the others continue.
"""

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from app.preprocessing.recipe import Balance, Task
from app.training.metrics import MetricChoice
from app.training.zoo import Candidate

# progress(stage, model name, position 1..total, total, score or None); stage: started | done | failed
Progress = Callable[[str, str, int, int, "ModelScore | None"], None]


@dataclass
class ModelScore:
    """One candidate's cross-validation result (all scores readable: RMSE positive, F1 0-1)."""

    name: str
    why: str
    score: float = float("nan")                          # the ranking metric, on unseen folds
    spread: float = 0.0                                  # its standard deviation across folds
    cv: dict[str, float] = field(default_factory=dict)   # every metric, unseen folds
    train: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    overfit: bool = False                                # far better on training rows than unseen rows
    error: str | None = None
    estimator: BaseEstimator | None = field(default=None, repr=False)  # best settings, refit on all training rows


class ModelComparer:
    OVERFIT_GAP = 0.10   # train vs unseen gap in R² / F1 that counts as overfitting

    def compare(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        task: Task,
        candidates: list[Candidate],
        metric: MetricChoice,
        folds: int,
        balance: Balance,
        seed: int = 42,
        progress: Progress | None = None,
    ) -> list[ModelScore]:
        """Return every model's score, best first (failed models last)."""
        splitter = (StratifiedKFold if task == "classification" else KFold)(folds, shuffle=True, random_state=seed)
        scores: list[ModelScore] = []
        for position, candidate in enumerate(candidates, 1):
            if progress:
                progress("started", candidate.name, position, len(candidates), None)
            score = self._score(candidate, X, y, task, metric, splitter, folds, balance, seed)
            scores.append(score)
            if progress:
                progress("failed" if score.error else "done", candidate.name, position, len(candidates), score)
        return self.rank(scores, metric)

    @staticmethod
    def rank(scores: list[ModelScore], metric: MetricChoice) -> list[ModelScore]:
        sign = -1 if metric.higher_is_better else 1
        return sorted(scores, key=lambda s: (s.error is not None, sign * s.score if not s.error else 0))

    # ------------------------------------------------------------------
    def _score(self, candidate: Candidate, X: pd.DataFrame, y: pd.Series, task: Task, metric: MetricChoice,
               splitter: Any, folds: int, balance: Balance, seed: int) -> ModelScore:
        result = ModelScore(candidate.name, candidate.why)
        estimator, grid = self._with_sampler(candidate, y, task, folds, balance, seed)
        started = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                search = GridSearchCV(estimator, grid, scoring=metric.scoring, refit=metric.key, cv=splitter,
                                      n_jobs=-1, return_train_score=True, error_score="raise")
                search.fit(X, y)
        except Exception as exc:  # noqa: BLE001 - one model failing must not stop the comparison
            result.error = f"{type(exc).__name__}: {str(exc)[:200]}"
            result.seconds = round(time.perf_counter() - started, 1)
            return result

        i, cv = search.best_index_, search.cv_results_
        result.cv = {k: MetricChoice.readable(k, float(cv[f"mean_test_{k}"][i])) for k in metric.scoring}
        result.train = {k: MetricChoice.readable(k, float(cv[f"mean_train_{k}"][i])) for k in metric.scoring}
        result.score, result.spread = result.cv[metric.key], float(cv[f"std_test_{metric.key}"][i])
        result.params = {k.rsplit("__", 1)[-1]: _plain(v) for k, v in search.best_params_.items()}
        result.overfit = bool(result.train[metric.gap_key] - result.cv[metric.gap_key] > self.OVERFIT_GAP)
        result.estimator = search.best_estimator_
        result.seconds = round(time.perf_counter() - started, 1)
        return result

    @staticmethod
    def _with_sampler(candidate: Candidate, y: pd.Series, task: Task, folds: int, balance: Balance,
                      seed: int) -> tuple[Any, dict[str, list[Any]]]:
        """Oversampling goes INSIDE each fold (imblearn Pipeline), never before the split."""
        if task != "classification" or balance not in ("smote", "random_over"):
            return candidate.make(), candidate.grid
        from imblearn.over_sampling import SMOTE, RandomOverSampler
        from imblearn.pipeline import Pipeline as ImbPipeline

        smallest_in_fold = int(np.bincount(np.asarray(y, dtype=int)).min() * (folds - 1) / folds)
        if balance == "smote" and smallest_in_fold >= 3:
            sampler = SMOTE(k_neighbors=min(5, smallest_in_fold - 1), random_state=seed)
        else:
            sampler = RandomOverSampler(random_state=seed)
        grid = {f"model__{k}": v for k, v in candidate.grid.items()}
        return ImbPipeline([("balance", sampler), ("model", candidate.make())]), grid


def _plain(value: Any) -> Any:
    """numpy numbers -> plain Python, so results save as JSON."""
    return value.item() if isinstance(value, np.generic) else value
