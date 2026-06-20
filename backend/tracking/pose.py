"""
MediaPipe Pose wrapper — uses the modern mediapipe.tasks API (mediapipe >= 0.10).

On first run, downloads the pose_landmarker.task model (~5 MB) from the
Google MediaPipe CDN and caches it under models/.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.vision.pose_landmarker import (
    PoseLandmark,
    PoseLandmarker,
    PoseLandmarkerOptions,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

log = logging.getLogger(__name__)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)
_MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "pose_landmarker_full.task"


def _ensure_model() -> str:
    if not _MODEL_PATH.exists():
        _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading pose model → %s", _MODEL_PATH)
        urllib.request.urlretrieve(_MODEL_URL, str(_MODEL_PATH))
        log.info("Pose model downloaded (%d KB)", _MODEL_PATH.stat().st_size // 1024)
    return str(_MODEL_PATH)


LM = PoseLandmark

JOINT_MAP = {
    "left_elbow":     (LM.LEFT_SHOULDER,  LM.LEFT_ELBOW,    LM.LEFT_WRIST),
    "right_elbow":    (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW,   LM.RIGHT_WRIST),
    "left_shoulder":  (LM.LEFT_ELBOW,     LM.LEFT_SHOULDER, LM.LEFT_HIP),
    "right_shoulder": (LM.RIGHT_ELBOW,    LM.RIGHT_SHOULDER, LM.RIGHT_HIP),
    "left_hip":       (LM.LEFT_SHOULDER,  LM.LEFT_HIP,      LM.LEFT_KNEE),
    "right_hip":      (LM.RIGHT_SHOULDER, LM.RIGHT_HIP,     LM.RIGHT_KNEE),
    "left_knee":      (LM.LEFT_HIP,       LM.LEFT_KNEE,     LM.LEFT_ANKLE),
    "right_knee":     (LM.RIGHT_HIP,      LM.RIGHT_KNEE,    LM.RIGHT_ANKLE),
}

SKELETON_CONNECTIONS = [
    (LM.LEFT_SHOULDER,  LM.RIGHT_SHOULDER),
    (LM.LEFT_SHOULDER,  LM.LEFT_HIP),
    (LM.RIGHT_SHOULDER, LM.RIGHT_HIP),
    (LM.LEFT_HIP,       LM.RIGHT_HIP),
    (LM.LEFT_SHOULDER,  LM.LEFT_ELBOW),
    (LM.LEFT_ELBOW,     LM.LEFT_WRIST),
    (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW),
    (LM.RIGHT_ELBOW,    LM.RIGHT_WRIST),
    (LM.LEFT_HIP,       LM.LEFT_KNEE),
    (LM.LEFT_KNEE,      LM.LEFT_ANKLE),
    (LM.RIGHT_HIP,      LM.RIGHT_KNEE),
    (LM.RIGHT_KNEE,     LM.RIGHT_ANKLE),
    (LM.LEFT_SHOULDER,  LM.LEFT_EAR),
    (LM.RIGHT_SHOULDER, LM.RIGHT_EAR),
]

DRAW_LANDMARKS = [
    LM.LEFT_WRIST, LM.RIGHT_WRIST,
    LM.LEFT_ELBOW, LM.RIGHT_ELBOW,
    LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER,
    LM.LEFT_HIP, LM.RIGHT_HIP,
    LM.LEFT_KNEE, LM.RIGHT_KNEE,
    LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
    LM.NOSE,
]


@dataclass
class StrokeEvent:
    frame_num: int
    timestamp: float
    side: str
    wrist_velocity: float
    shoulder_angle: float


@dataclass
class PoseResult:
    detected: bool
    landmarks_px: dict[int, tuple[int, int]]
    landmarks_norm: dict[int, tuple[float, float, float]]
    joint_angles: dict[str, float]
    wrist_velocity: dict[str, float]
    hip_midpoint_px: Optional[tuple[int, int]]
    hip_midpoint_norm: Optional[tuple[float, float]]
    keypoints_json: str
    stroke_event: Optional[StrokeEvent] = None


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba, bc = a - b, c - b
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


_EMPTY_RESULT = PoseResult(
    detected=False,
    landmarks_px={}, landmarks_norm={},
    joint_angles={}, wrist_velocity={"left": 0.0, "right": 0.0},
    hip_midpoint_px=None, hip_midpoint_norm=None,
    keypoints_json="{}",
)


class PoseTracker:
    WRIST_VELOCITY_THRESHOLD = 6.0
    SHOULDER_ANGLE_THRESHOLD = 110.0
    STROKE_COOLDOWN = 0.4

    def __init__(self):
        model_path = _ensure_model()
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._wrist_history: dict[str, deque] = {
            "left": deque(maxlen=5),
            "right": deque(maxlen=5),
        }
        self._last_stroke_time = 0.0
        self._frame_num = 0

    def process(self, frame_bgr: np.ndarray) -> PoseResult:
        self._frame_num += 1
        h, w = frame_bgr.shape[:2]

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection = self._landmarker.detect(mp_image)

        if not detection.pose_landmarks:
            return _EMPTY_RESULT

        lms: list[NormalizedLandmark] = detection.pose_landmarks[0]

        landmarks_px   = {i: (int(l.x * w), int(l.y * h)) for i, l in enumerate(lms)}
        landmarks_norm = {i: (l.x, l.y, l.z) for i, l in enumerate(lms)}

        joint_angles: dict[str, float] = {}
        for name, (a_id, b_id, c_id) in JOINT_MAP.items():
            ai, bi, ci = a_id.value, b_id.value, c_id.value
            a = np.array([lms[ai].x * w, lms[ai].y * h])
            b = np.array([lms[bi].x * w, lms[bi].y * h])
            c = np.array([lms[ci].x * w, lms[ci].y * h])
            joint_angles[name] = _angle(a, b, c)

        wrist_velocity = {"left": 0.0, "right": 0.0}
        for side, lm_id in (("left", LM.LEFT_WRIST), ("right", LM.RIGHT_WRIST)):
            cur = np.array(landmarks_px[lm_id.value], dtype=float)
            hist = self._wrist_history[side]
            if hist:
                wrist_velocity[side] = float(np.linalg.norm(cur - hist[-1]))
            hist.append(cur)

        lh, rh = lms[LM.LEFT_HIP.value], lms[LM.RIGHT_HIP.value]
        hip_px   = (int((lh.x + rh.x) / 2 * w), int((lh.y + rh.y) / 2 * h))
        hip_norm = ((lh.x + rh.x) / 2, (lh.y + rh.y) / 2)

        stroke_event = None
        now = time.time()
        if now - self._last_stroke_time > self.STROKE_COOLDOWN:
            for side in ("right", "left"):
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

        rw = LM.RIGHT_WRIST.value
        kp_data = {
            str(i): {"x": round(n[0], 4), "y": round(n[1], 4), "z": round(n[2], 4)}
            for i, n in landmarks_norm.items()
        }
        kp_data["_angles"] = {k: round(v, 2) for k, v in joint_angles.items()}
        kp_data["RIGHT_WRIST"] = {"y": round(lms[rw].y, 4)}

        return PoseResult(
            detected=True,
            landmarks_px=landmarks_px,
            landmarks_norm=landmarks_norm,
            joint_angles=joint_angles,
            wrist_velocity=wrist_velocity,
            hip_midpoint_px=hip_px,
            hip_midpoint_norm=hip_norm,
            keypoints_json=json.dumps(kp_data),
            stroke_event=stroke_event,
        )

    def draw_skeleton(self, frame_bgr: np.ndarray, pose_result: PoseResult) -> np.ndarray:
        if not pose_result.detected:
            return frame_bgr

        lm_px = pose_result.landmarks_px
        for a_lm, b_lm in SKELETON_CONNECTIONS:
            ai, bi = a_lm.value, b_lm.value
            if ai in lm_px and bi in lm_px:
                cv2.line(frame_bgr, lm_px[ai], lm_px[bi], (200, 200, 200), 2, cv2.LINE_AA)

        for lm_id in DRAW_LANDMARKS:
            idx = lm_id.value
            if idx in lm_px:
                cv2.circle(frame_bgr, lm_px[idx], 5, (0, 229, 160), -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, lm_px[idx], 5, (255, 255, 255), 1, cv2.LINE_AA)

        if pose_result.hip_midpoint_px:
            cv2.circle(frame_bgr, pose_result.hip_midpoint_px, 7, (255, 200, 0), -1, cv2.LINE_AA)

        return frame_bgr

    def close(self) -> None:
        self._landmarker.close()
