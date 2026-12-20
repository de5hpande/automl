"""Which score ranks the models, chosen from the problem type and the class balance."""

from dataclasses import dataclass
from typing import Any

from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score

from app.preprocessing.recipe import Balance, Task

ERRORS = {"rmse", "mae"}  # lower is better; sklearn reports them negated


@dataclass
class MetricChoice:
    key: str                  # the score that ranks models ('rmse', 'f1', 'f1_macro')
    label: str                # shown to the user
    higher_is_better: bool
    why: str
    scoring: dict[str, Any]   # every score measured in cross-validation (sklearn scorers)
    gap_key: str              # 0-1 score used for the overfitting check (train vs unseen rows)

    @staticmethod
    def readable(key: str, value: float) -> float:
        """Flip sklearn's negated error scores back to normal (RMSE positive)."""
        return -value if key in ERRORS else value


def choose_metric(task: Task, classes: int, balance: Balance) -> MetricChoice:
    if task == "regression":
        return MetricChoice(
            "rmse", "RMSE", False, "the typical size of a prediction error, in the same unit as the target",
            {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}, "r2",
        )
    quiet = {"zero_division": 0}  # a weak model predicting no positives scores 0, without warnings
    if classes > 2:
        return MetricChoice(
            "f1_macro", "Macro F1", True, "every class counts equally, even the small ones",
            {"f1_macro": make_scorer(f1_score, average="macro", **quiet), "accuracy": "accuracy"}, "f1_macro",
        )
    why = ("the classes are imbalanced, so accuracy would look good even if the small class is always missed"
           if balance != "none" else "it balances wrongly flagged rows against missed ones")
    return MetricChoice(
        "f1", "F1", True, why,
        {"f1": make_scorer(f1_score, **quiet), "accuracy": "accuracy",
         "precision": make_scorer(precision_score, **quiet), "recall": make_scorer(recall_score, **quiet),
         "roc_auc": "roc_auc"},
        "f1",
    )
