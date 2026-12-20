"""Plain-language messages before and after training (facts from code, no LLM)."""

from app.training.metrics import MetricChoice
from app.training.trainer import TrainingResult
from app.training.zoo import ModelLineup


def explain_plan(target: str, task: str, found: ModelLineup, metric: MetricChoice, folds: int,
                 train_rows: int, test_rows: int, selected: int | None = None) -> str:
    kind = "a number, so this is regression" if task == "regression" else "a category, so this is classification"
    total = len(found.candidates)
    count = f"{selected} of the {total} suitable models" if selected is not None and selected < total else f"{total} models"
    lines = [
        f"**Training models to predict {target}** ({kind}).", "",
        f"I'll compare **{count}** on the {train_rows:,} training rows. Each one is checked "
        f"with {folds}-fold cross-validation: trained {folds} times, each time scored on a part of the rows it "
        f"did not learn from. They are ranked by **{metric.label}**: {metric.why}. "
        f"The {test_rows:,} test rows stay untouched until the end; only the winner is scored on them.", "",
        "| Model | Why it is in the list |", "|---|---|",
    ]
    lines += [f"| {c.name} | {c.why} |" for c in found.candidates]
    if found.skipped:
        lines += ["", "Left out: " + "; ".join(f"{name} ({reason})" for name, reason in found.skipped) + "."]
    return "\n".join(lines)


def describe_result(result: TrainingResult) -> str:
    metric, test = result.metric, result.test
    lines = [f"**{result.best.name} is the best model for predicting {result.target}.**", "",
             f"Why: {result.reason}.", "", _test_sentence(result), "",
             *([f"⚠ **Heads-up:** {result.details['warning']}", ""] if result.details.get("warning") else []),
             f"| Rank | Model | {metric.label} | {_second_label(result)} | Time |", "|---|---|---|---|---|"]
    rank = 0
    for score in result.leaderboard:
        if score.error:
            continue
        rank += 1
        name = f"**{score.name}**" if score is result.best else score.name
        flag = " ⚠ overfits" if score.overfit else ""
        lines.append(f"| {rank} | {name}{flag} | {_fmt(score.score, metric.key)} | "
                     f"{_fmt(score.cv.get(_second_key(result), float('nan')), _second_key(result))} | {score.seconds:.0f}s |")
    failed = [s for s in result.leaderboard if s.error]
    if failed:
        lines += ["", "Could not train: " + "; ".join(f"{s.name} ({s.error})" for s in failed) + "."]
    if any(s.overfit for s in result.leaderboard):
        lines += ["", "⚠ overfits = scores much better on the rows it learned from than on new rows."]
    lines += ["", f"Scores in the table come from cross-validation on the training rows; the test score above "
                  f"is from {result.details['test_rows']:,} rows no model saw. The trained model is saved and "
                  f"can now make predictions."]
    return "\n".join(lines)


def _test_sentence(result: TrainingResult) -> str:
    test, rows = result.test, result.details["test_rows"]
    if result.task == "regression":
        return (f"On {rows:,} test rows it had never seen, its predictions are off by about **{_fmt(test['mae'], 'mae')}** "
                f"on average (RMSE {_fmt(test['rmse'], 'rmse')}), and it explains **{test['r2']:.0%}** of the "
                f"differences in {result.target} (R² {test['r2']:.3f}).")
    classes = test.get("classes") or []
    sentence = f"On {rows:,} test rows it had never seen, it was right **{test['accuracy']:.0%}** of the time"
    if len(classes) == 2:
        yes = classes[1]
        sentence += (f". Of the rows that really were '{yes}', it caught **{test['recall']:.0%}**; when it said "
                     f"'{yes}', it was right **{test['precision']:.0%}** of the time (F1 {test['f1']:.3f})")
        if "auc" in test:
            sentence += f", ROC-AUC {test['auc']:.3f}"
    else:
        sentence += f" (macro F1 {test['f1']:.3f}, every class counted equally)"
    return sentence + "."


def _second_key(result: TrainingResult) -> str:
    return "r2" if result.task == "regression" else "accuracy"


def _second_label(result: TrainingResult) -> str:
    return "R²" if result.task == "regression" else "Accuracy"


def _fmt(value: float, key: str) -> str:
    if value != value:  # NaN
        return "-"
    if key in ("rmse", "mae"):
        return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.3f}"
    if key in ("accuracy", "f1", "f1_macro", "precision", "recall"):
        return f"{value:.1%}"
    return f"{value:.3f}"
