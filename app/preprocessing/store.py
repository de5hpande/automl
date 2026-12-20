"""Saves prepared data and the fitted steps under the session folder (deleted with the session)."""

from pathlib import Path
from typing import Any

import joblib

from app.preprocessing.builder import PreparedData
from app.preprocessing.recipe import Recipe


class RecipeStore:
    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def save(self, session_id: str, prepared: PreparedData, recipe: Recipe) -> dict[str, Any]:
        folder = self._root / "sessions" / session_id / "prepared"
        folder.mkdir(parents=True, exist_ok=True)
        prepared.train.to_parquet(folder / "train.parquet", index=False)
        prepared.test.to_parquet(folder / "test.parquet", index=False)
        joblib.dump(
            {"transformer": prepared.transformer, "target_encoder": prepared.target_encoder, "recipe": recipe},
            folder / "recipe.joblib",
        )
        return {"folder": folder.as_posix(), "recipe": recipe.model_dump(), **prepared.details}
