"""Saves prepared data and the fitted steps under the session folder (deleted with the session)."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.core.exceptions import PreprocessingError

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
        if prepared.train_real is not None:  # real rows only: model comparison balances inside each fold
            prepared.train_real.to_parquet(folder / "train_real.parquet", index=False)
        joblib.dump(
            {"transformer": prepared.transformer, "target_encoder": prepared.target_encoder, "recipe": recipe},
            folder / "recipe.joblib",
        )
        return {"folder": folder.as_posix(), "recipe": recipe.model_dump(), **prepared.details}

    def load(self, session_id: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """(real training rows, test rows, {"transformer", "target_encoder", "recipe"}) for model training."""
        folder = self._root / "sessions" / session_id / "prepared"
        if not (folder / "recipe.joblib").exists():
            raise PreprocessingError("The data has not been prepared for a model yet")
        real = folder / "train_real.parquet"
        train = pd.read_parquet(real if real.exists() else folder / "train.parquet")
        return train, pd.read_parquet(folder / "test.parquet"), joblib.load(folder / "recipe.joblib")
