"""
Shot classifier — rule engine + optional sklearn SGDClassifier.

Feature vector (6 values) at each impact frame:
  [right_elbow_angle, right_shoulder_angle, wrist_velocity,
   right_hip_angle, right_knee_angle, wrist_height_norm]

Shot labels:
  SMASH | CLEAR | DROP | NET | DRIVE | SERVE | UNKNOWN
"""
from __future__ import annotations

import enum
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent / "models" / "shot_classifier.pkl"


class ShotLabel(str, enum.Enum):
    SMASH   = "SMASH"
    CLEAR   = "CLEAR"
    DROP    = "DROP"
    NET     = "NET"
    DRIVE   = "DRIVE"
    SERVE   = "SERVE"
    UNKNOWN = "UNKNOWN"

    # Emoji for HUD display
    @property
    def emoji(self) -> str:
        return {
            "SMASH": "💥", "CLEAR": "🏹", "DROP": "⬇️",
            "NET":   "🥅", "DRIVE": "➡️", "SERVE": "🏸",
            "UNKNOWN": "❓",
        }[self.value]


def _extract_features(
    joint_angles: dict[str, float],
    wrist_velocity: float,
    wrist_height_norm: float,  # 0=top of frame, 1=bottom
) -> np.ndarray:
    return np.array([
        joint_angles.get("right_elbow",    150.0),
        joint_angles.get("right_shoulder",  90.0),
        wrist_velocity,
        joint_angles.get("right_hip",      170.0),
        joint_angles.get("right_knee",     170.0),
        wrist_height_norm,
    ], dtype=np.float32)


def _rule_engine(features: np.ndarray) -> ShotLabel:
    """Deterministic rule engine — no training data required."""
    elbow, shoulder, wrist_vel, hip, knee, wrist_h = features

    # Smash: arm fully extended overhead, high wrist, fast swing
    if shoulder > 150 and elbow < 140 and wrist_vel > 7 and wrist_h < 0.35:
        return ShotLabel.SMASH

    # Clear: arm raised, wrist high, moderate-high speed
    if shoulder > 130 and wrist_vel > 4 and wrist_h < 0.45:
        return ShotLabel.CLEAR

    # Net shot: wrist at or below net height, slow swing
    if wrist_h > 0.55 and wrist_vel < 5 and shoulder < 130:
        return ShotLabel.NET

    # Drive: mid-height wrist, fast swing, lower shoulder angle
    if 0.35 < wrist_h < 0.65 and wrist_vel > 5 and shoulder < 130:
        return ShotLabel.DRIVE

    # Drop: arm raised but slow swing (deceptive)
    if shoulder > 120 and wrist_vel < 4 and wrist_h < 0.5:
        return ShotLabel.DROP

    # Serve: very slow swing
    if wrist_vel < 2.5:
        return ShotLabel.SERVE

    return ShotLabel.UNKNOWN


class ShotClassifier:
    LABEL_ORDER = [l.value for l in ShotLabel]

    def __init__(self):
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        if MODEL_PATH.exists():
            try:
                import joblib
                self._model = joblib.load(str(MODEL_PATH))
                log.info("ShotClassifier loaded sklearn model from %s", MODEL_PATH)
            except Exception:
                log.exception("ShotClassifier model load failed — using rule engine")

    def predict(
        self,
        joint_angles: dict[str, float],
        wrist_velocity: float,
        wrist_height_norm: float,
    ) -> ShotLabel:
        features = _extract_features(joint_angles, wrist_velocity, wrist_height_norm)

        if self._model is not None:
            try:
                label_str = self._model.predict(features.reshape(1, -1))[0]
                return ShotLabel(label_str)
            except Exception:
                pass  # fall through to rule engine

        return _rule_engine(features)

    def train_from_db(self, frames: list[dict]) -> dict:
        """
        Train (or retrain) the SGDClassifier from labelled frames in the DB.
        Returns training summary.
        """
        from sklearn.linear_model import SGDClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        import joblib

        X, y = [], []
        for f in frames:
            if not f.get("shot_label") or f["shot_label"] == "UNKNOWN":
                continue
            try:
                angles = json.loads(f["keypoints_json"]).get("_angles", {})
                kp = json.loads(f["keypoints_json"])
                wrist_h = kp.get("RIGHT_WRIST", {}).get("y", 0.5)
                # wrist_velocity not stored in DB frames, approximate from shuttle speed
                wrist_vel = (f.get("shuttle_speed_kmh") or 0) / 3.6 / 10
                features = _extract_features(angles, wrist_vel, wrist_h)
                X.append(features)
                y.append(f["shot_label"])
            except Exception:
                continue

        if len(X) < 20:
            return {"error": f"Not enough labelled frames ({len(X)}). Need at least 20."}

        X_arr = np.array(X)
        y_arr = np.array(y)

        clf = make_pipeline(
            StandardScaler(),
            SGDClassifier(loss="hinge", max_iter=1000, random_state=42),
        )
        clf.fit(X_arr, y_arr)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, str(MODEL_PATH))
        self._model = clf

        return {
            "samples": len(X),
            "classes": list(set(y)),
            "model_path": str(MODEL_PATH),
        }
