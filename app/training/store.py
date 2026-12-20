"""Saves the trained model and its results under the session folder (deleted with the session)."""

import json
from pathlib import Path
from typing import Any

import joblib

from app.training.trainer import TrainingResult


class TrainingStore:
    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def folder(self, session_id: str) -> Path:
        return self._root / "sessions" / session_id / "training"

    def save(self, session_id: str, result: TrainingResult, target_encoder: Any = None) -> dict[str, Any]:
        """model.joblib: cleaned data in -> prediction out.  results.json: everything the UI shows."""
        folder = self.folder(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": result.pipeline, "target_encoder": target_encoder,
                     "target": result.target, "task": result.task}, folder / "model.joblib")
        payload = result.to_dict()
        (folder / "results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return {"folder": folder.as_posix(), **payload}

    def load_results(self, session_id: str) -> dict[str, Any] | None:
        path = self.folder(session_id) / "results.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
