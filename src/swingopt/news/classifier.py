from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from swingopt.constants import REGIMES


class RegimeClassifier:
    EVENT_TYPES = ("CPI", "NFP", "FOMC", "PPI", "GDP", "RETAIL_SALES", "ISM", "UNKNOWN")

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=2000, random_state=42)
        self.event_types = list(self.EVENT_TYPES)
        self.feature_names: list[str] = []

    def _event_onehot(self, events: list[dict]) -> dict[str, float]:
        vec = {e: 0.0 for e in self.event_types}
        for ev in events:
            et = ev.get("type", "UNKNOWN")
            if et not in vec:
                et = "UNKNOWN"
            vec[et] = 1.0
        return vec

    def build_feature_vector(
        self,
        indices: dict[str, float],
        events: list[dict],
    ) -> np.ndarray:
        ev = self._event_onehot(events)
        feats = {
            "MEII": indices["MEII"],
            "RVRI": indices["RVRI"],
            "IVRI": indices["IVRI"],
            "TSTI": indices["TSTI"],
            "PDI": indices["PDI"],
            "PDI_sign": indices.get("PDI_sign", 0.0),
            "LSI": indices["LSI"],
            **{f"evt_{k}": ev[k] for k in self.event_types},
        }
        if not self.feature_names:
            self.feature_names = list(feats.keys())
        return np.array([feats[k] for k in self.feature_names], dtype=float)

    def fit(self, X: np.ndarray, y: list[str]) -> RegimeClassifier:
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def predict_proba(self, x: np.ndarray) -> dict[str, float]:
        probs = self.model.predict_proba(self.scaler.transform(x.reshape(1, -1)))[0]
        return {c: float(p) for c, p in zip(self.model.classes_, probs)}

    def predict(self, x: np.ndarray) -> tuple[str, float]:
        probs = self.predict_proba(x)
        best = max(probs, key=probs.get)
        return best, probs[best]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "model": self.model,
                "event_types": self.event_types,
                "feature_names": self.feature_names,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> RegimeClassifier:
        data = joblib.load(path)
        obj = cls()
        obj.scaler = data["scaler"]
        obj.model = data["model"]
        obj.event_types = data["event_types"]
        obj.feature_names = data["feature_names"]
        if any(n.startswith("news_") for n in obj.feature_names):
            raise ValueError(
                f"Classifier at {path} uses legacy news features. Retrain: swingopt train"
            )
        return obj

    def export_metrics(self, path: Path, report: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "macro_f1": report["macro_f1"],
                    "per_class": report["per_class"],
                    "matrix": report["matrix"].tolist(),
                    "labels": report["labels"],
                },
                indent=2,
            )
        )
