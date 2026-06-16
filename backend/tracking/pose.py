"""
MediaPipe Pose wrapper.

Extracts 33 body keypoints, computes joint angles, detects stroke events.
Draws the skeleton overlay onto BGR frames.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe landmark indices
_LM = mp.solutions.pose.PoseLandmark
JOINT_MAP = {
    "left_elbow":    (_LM.LEFT_SHOULDER,  _LM.LEFT_ELBOW,   _LM.LEFT_WRIST),
    "right_elbow":   (_LM.RIGHT_SHOULDER, _LM.RIGHT_ELBOW,  _LM.RIGHT_WRIST),
    "left_shoulder": (_LM.LEFT_ELBOW,     _LM.LEFT_SHOULDER, _LM.LEFT_HIP),
    "right_shoulder":(_LM.RIGHT_ELBOW,    _LM.RIGHT_SHOULDER,_LM.RIGHT_HIP),
    "left_hip":      (_LM.LEFT_SHOULDER,  _LM.LEFT_HIP,      _LM.LEFT_KNEE),
    "right_hip":     (_LM.RIGHT_SHOULDER, _LM.RIGHT_HIP,     _LM.RIGHT_KNEE),
    "left_knee":     (_LM.LEFT_HIP,       _LM.LEFT_KNEE,     _LM.LEFT_ANKLE),
    "right_knee":    (_LM.RIGHT_HIP,      _LM.RIGHT_KNEE,    _LM.RIGHT_ANKLE),
}


@dataclass
class StrokeEvent:
    frame_num: int
    timestamp: float
    side: str          # 'left' | 'right'
    wrist_velocity: float
    shoulder_angle: float


@dataclass
class PoseResult:
    detected: bool
    landmarks_px: dict[str, tuple[int, int]]   # name → (x_px, y_px)
    landmarks_norm: dict[str, tuple[float, float, float]]  # name → (x, y, z)
    joint_angles: dict[str, float]              # joint name → degrees
    wrist_velocity: dict[str, float]            # 'left'/'right' → px/frame
    hip_midpoint_px: Optional[tuple[int, int]]
    hip_midpoint_norm: Optional[tuple[float, float]]
    keypoints_json: str
    stroke_event: Optional[StrokeEvent] = None


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b (degrees)."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9
    cos_val = np.dot(ba, bc) / denom
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


class PoseTracker:
    WRIST_VELOCITY_THRESHOLD = 6.0   # px/frame
    SHOULDER_ANGLE_THRESHOLD = 120.0  # degrees
    STROKE_COOLDOWN = 0.4            # seconds between strokes

    def __init__(self, model_complexity: int = 1):
        self._mp_pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._drawing = mp.solutions.drawing_utils
        self._drawing_spec_lm = mp.solutions.drawing_utils.DrawingSpec(
            color=(0, 229, 160), thickness=2, circle_radius=3
        )
        self._drawing_spec_conn = mp.solutions.drawing_utils.DrawingSpec(
            color=(255, 255, 255), thickness=2
        )

        # Velocity tracking (rolling 5-frame buffer per wrist)
        self._wrist_history: dict[str, deque] = {
            "left": deque(maxlen=5),
            "right": deque(maxlen=5),
        }
        self._last_stroke_time = 0.0
        self._frame_num = 0

    def process(self, frame_bgr: np.ndarray) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._mp_pose.process(rgb)

        self._frame_num += 1

        if not results.pose_landmarks:
            return PoseResult(
                detected=False,
                landmarks_px={},
                landmarks_norm={},
                joint_angles={},
                wrist_velocity={"left": 0.0, "right": 0.0},
                hip_midpoint_px=None,
                hip_midpoint_norm=None,
                keypoints_json="{}",
            )

        lms = results.pose_landmarks.landmark

        # ── Pixel & normalised coordinates ──────────────────────────────────
        def px(lm_id) -> tuple[int, int]:
            l = lms[lm_id]
            return (int(l.x * w), int(l.y * h))

        def norm(lm_id) -> tuple[float, float, float]:
            l = lms[lm_id]
            return (l.x, l.y, l.z)

        landmarks_px = {lm.name: px(lm.value) for lm in mp.solutions.pose.PoseLandmark}
        landmarks_norm = {lm.name: norm(lm.value) for lm in mp.solutions.pose.PoseLandmark}

        # ── Joint angles ────────────────────────────────────────────────────
        joint_angles: dict[str, float] = {}
        for joint_name, (a_id, b_id, c_id) in JOINT_MAP.items():
            a = np.array([lms[a_id].x * w, lms[a_id].y * h])
            b = np.array([lms[b_id].x * w, lms[b_id].y * h])
            c = np.array([lms[c_id].x * w, lms[c_id].y * h])
            joint_angles[joint_name] = _angle(a, b, c)

        # ── Wrist velocity ───────────────────────────────────────────────────
        wrist_velocity = {"left": 0.0, "right": 0.0}
        for side, lm_id in [("left", _LM.LEFT_WRIST), ("right", _LM.RIGHT_WRIST)]:
            cur = np.array(px(lm_id), dtype=float)
            history = self._wrist_history[side]
            if history:
                prev = history[-1]
                vel = float(np.linalg.norm(cur - prev))
                wrist_velocity[side] = vel
            history.append(cur)

        # ── Hip midpoint ────────────────────────────────────────────────────
        lh = lms[_LM.LEFT_HIP]
        rh = lms[_LM.RIGHT_HIP]
        hip_px = (int((lh.x + rh.x) / 2 * w), int((lh.y + rh.y) / 2 * h))
        hip_norm = ((lh.x + rh.x) / 2, (lh.y + rh.y) / 2)

        # ── Stroke detection ────────────────────────────────────────────────
        stroke_event = None
        now = time.time()
        if now - self._last_stroke_time > self.STROKE_COOLDOWN:
            for side in ["right", "left"]:
                vel = wrist_velocity[side]
                sh_angle = joint_angles.get(f"{side}_shoulder", 0)
                if vel > self.WRIST_VELOCITY_THRESHOLD and sh_angle > self.SHOULDER_ANGLE_THRESHOLD:
                    stroke_event = StrokeEvent(
                        frame_num=self._frame_num,
                        timestamp=now,
                        side=side,
                        wrist_velocity=vel,
                        shoulder_angle=sh_angle,
                    )
                    self._last_stroke_time = now
                    break

        # ── Serialise keypoints ──────────────────────────────────────────────
        kp_data = {
            name: {"x": v[0], "y": v[1], "z": v[2]}
            for name, v in landmarks_norm.items()
        }
        kp_data["_angles"] = {k: round(v, 2) for k, v in joint_angles.items()}
        keypoints_json = json.dumps(kp_data)

        return PoseResult(
            detected=True,
            landmarks_px=landmarks_px,
            landmarks_norm=landmarks_norm,
            joint_angles=joint_angles,
            wrist_velocity=wrist_velocity,
            hip_midpoint_px=hip_px,
            hip_midpoint_norm=hip_norm,
            keypoints_json=keypoints_json,
            stroke_event=stroke_event,
        )

    def draw_skeleton(self, frame_bgr: np.ndarray, pose_result: PoseResult) -> np.ndarray:
        """Draw skeleton onto frame and return it (modifies in-place)."""
        if not pose_result.detected:
            return frame_bgr

        # Re-run MediaPipe to get the landmarks object for drawing utils
        # (we cache the last result internally for efficiency)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._mp_pose.process(rgb)
        if results.pose_landmarks:
            self._drawing.draw_landmarks(
                frame_bgr,
                results.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
                self._drawing_spec_lm,
                self._drawing_spec_conn,
            )
        return frame_bgr

    def close(self) -> None:
        self._mp_pose.close()
