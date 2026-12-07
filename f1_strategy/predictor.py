from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILE = "win_predictor_model.pkl"
ENCODERS_FILE = "encoders.pkl"
CATEGORICAL = ("Weather", "Track_Type", "Tyre_Strategy", "Style")
FEATURES = ("Starting_Position", *CATEGORICAL)


@dataclass
class WinPredictor:
    model: Any
    encoders: dict[str, Any]

    @classmethod
    def load(cls, model_dir: Path = MODEL_DIR) -> WinPredictor:
        model = joblib.load(model_dir / MODEL_FILE)
        encoders = joblib.load(model_dir / ENCODERS_FILE)
        missing = set(CATEGORICAL) - set(encoders)
        if missing:
            raise ValueError(f"encoders file is missing: {sorted(missing)}")
        return cls(model, encoders)

    def options(self, feature: str) -> list[str]:
        return [str(c) for c in self.encoders[feature].classes_]

    def _frame(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=list(FEATURES))
        for col in CATEGORICAL:
            unknown = set(df[col]) - set(self.options(col))
            if unknown:
                raise ValueError(f"unknown {col} value(s): {sorted(unknown)}")
            df[col] = self.encoders[col].transform(df[col])
        return df

    def predict(
        self,
        starting_position: int,
        weather: str,
        track_type: str,
        tyre_strategy: str,
        style: str,
    ) -> float:
        if not 1 <= starting_position <= 20:
            raise ValueError("starting_position must be between 1 and 20")
        row = {
            "Starting_Position": starting_position,
            "Weather": weather,
            "Track_Type": track_type,
            "Tyre_Strategy": tyre_strategy,
            "Style": style,
        }
        return float(self.model.predict_proba(self._frame([row]))[0, 1])

    def grid_curve(self, weather: str, track_type: str, tyre_strategy: str, style: str) -> np.ndarray:
        rows = [
            {
                "Starting_Position": pos,
                "Weather": weather,
                "Track_Type": track_type,
                "Tyre_Strategy": tyre_strategy,
                "Style": style,
            }
            for pos in range(1, 21)
        ]
        return self.model.predict_proba(self._frame(rows))[:, 1]

    def feature_importances(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=list(FEATURES)).sort_values()
