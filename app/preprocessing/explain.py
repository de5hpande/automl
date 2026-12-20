"""Explains a Recipe in plain language before anything runs (no tool or library names)."""

from app.preprocessing.recipe import ACTION_LABEL, Recipe


def explain_recipe(recipe: Recipe) -> str:
    kind = "a number, so this is regression" if recipe.task == "regression" else "classes, so this is classification"
    lines = [
        f"**Preparing your data to predict {recipe.target}** ({kind}). Nothing is changed yet.",
        "",
        "| Column | What we'll do | Why |",
        "|---|---|---|",
        *(f"| {s.column} | {ACTION_LABEL[s.action]} | {s.reason} |" for s in recipe.steps),
        "",
        f"**Split:** {1 - recipe.test_size:.0%} of rows for training, {recipe.test_size:.0%} kept for testing. "
        "Everything above is learned from the training rows only, so the test stays fair.",
        "",
        f"**Class balance:** {recipe.balance_reason}.",
        "",
        "Your cleaned data stays as it is; the prepared copy is saved separately. "
        "Change any row in the card if you prefer a different choice, then approve.",
    ]
    return "\n".join(lines)
