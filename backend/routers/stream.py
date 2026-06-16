"""
WebSocket streaming endpoint.

Protocol:
  Client → Server : binary JPEG frame bytes
  Server → Client : binary annotated JPEG frame
  Server → Client : text JSON  {"type":"hud", "speed":142.3, "shot":"SMASH", ...}
  Server → Client : text JSON  {"type":"event", "event":"stroke", ...}
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..data.db import create_session, end_session, frame_writer
from ..tracking.pose import PoseTracker
from ..tracking.shuttle import ShuttleTracker
from ..tracking.homography import CourtCalibrator
from ..analysis.speed import SpeedEstimator
from ..analysis.movement import MovementAnalyser
from ..analysis.shot_classifier import ShotClassifier, ShotLabel

router = APIRouter(tags=["stream"])

# ── Shared resources (set from main.py) ─────────────────────────────────────
_calibrator: Optional[CourtCalibrator] = None


def set_calibrator(cal: CourtCalibrator) -> None:
    global _calibrator
    _calibrator = cal


# ── Per-session processing pipeline ─────────────────────────────────────────

class Pipeline:
    TARGET_FPS = 20.0

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.frame_num = 0
        self.rally_start = time.time()
        self.last_shot: Optional[str] = None
        self.last_shot_time: float = 0.0

        self.pose = PoseTracker(model_complexity=1)
        self.shuttle = ShuttleTracker()
        self.classifier = ShotClassifier()
        self.movement = MovementAnalyser()

        ppm = _calibrator.pixels_per_metre if _calibrator else None
        self.speed_est = SpeedEstimator(fps=self.TARGET_FPS, pixels_per_metre=ppm)

    def process(self, jpeg_bytes: bytes) -> tuple[bytes, dict]:
        """Run full pipeline on one JPEG frame. Returns (annotated_jpeg, hud_dict)."""
        t0 = time.time()

        # Decode
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jpeg_bytes, {}

        h, w = frame.shape[:2]
        self.frame_num += 1
        ts_ms = int(time.time() * 1000)

        # ── Pose ─────────────────────────────────────────────────────────────
        pose_result = self.pose.process(frame)

        # ── Shuttle ──────────────────────────────────────────────────────────
        shuttle_det = self.shuttle.detect(frame)

        # ── Speed ────────────────────────────────────────────────────────────
        if _calibrator and _calibrator.pixels_per_metre:
            self.speed_est.update_calibration(_calibrator.pixels_per_metre)
        speed_reading = self.speed_est.update(shuttle_det)

        # ── Movement ─────────────────────────────────────────────────────────
        court_pos = None
        if pose_result.detected and _calibrator and _calibrator.is_calibrated:
            hip = pose_result.hip_midpoint_px
            if hip:
                court_pos = _calibrator.pixel_to_court(hip[0], hip[1])

        distance_m = self.movement.update(
            court_pos[0] if court_pos else None,
            court_pos[1] if court_pos else None,
        )

        # ── Shot classification ───────────────────────────────────────────────
        shot_label = ShotLabel.UNKNOWN
        if pose_result.detected and (pose_result.stroke_event or speed_reading.is_impact):
            wrist_h = 0.5
            if "RIGHT_WRIST" in pose_result.landmarks_norm:
                wrist_h = pose_result.landmarks_norm["RIGHT_WRIST"][1]
            elif "LEFT_WRIST" in pose_result.landmarks_norm:
                wrist_h = pose_result.landmarks_norm["LEFT_WRIST"][1]

            wrist_vel = max(
                pose_result.wrist_velocity.get("right", 0),
                pose_result.wrist_velocity.get("left", 0),
            )
            shot_label = self.classifier.predict(
                pose_result.joint_angles, wrist_vel, wrist_h
            )
            self.last_shot = shot_label.value
            self.last_shot_time = time.time()

        # ── Draw overlays ─────────────────────────────────────────────────────
        if pose_result.detected:
            self.pose.draw_skeleton(frame, pose_result)

        self.shuttle.draw_trajectory(frame)

        if _calibrator and _calibrator.is_calibrated:
            _calibrator.draw_court_overlay(frame)

        # Shot label flash (2 seconds)
        if self.last_shot and (time.time() - self.last_shot_time) < 2.0:
            _draw_shot_label(frame, self.last_shot)

        # ── Persist frame ─────────────────────────────────────────────────────
        frame_writer.write(
            session_id=self.session_id,
            frame_num=self.frame_num,
            timestamp_ms=ts_ms,
            keypoints_json=pose_result.keypoints_json if pose_result.detected else None,
            shuttle_x=shuttle_det.x,
            shuttle_y=shuttle_det.y,
            shuttle_speed_kmh=speed_reading.speed_kmh if shuttle_det.detected else None,
            shot_label=self.last_shot,
            player_court_x=court_pos[0] if court_pos else None,
            player_court_y=court_pos[1] if court_pos else None,
        )

        # ── Encode ───────────────────────────────────────────────────────────
        _, jpeg_out = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82]
        )

        # ── HUD JSON ─────────────────────────────────────────────────────────
        rally_s = int(time.time() - self.rally_start)
        hud = {
            "type": "hud",
            "speed": speed_reading.speed_kmh,
            "shot": self.last_shot or "—",
            "shot_emoji": ShotLabel(self.last_shot).emoji if self.last_shot else "🏸",
            "distance": round(distance_m, 1),
            "rally_time": f"{rally_s // 60:02d}:{rally_s % 60:02d}",
            "is_impact": speed_reading.is_impact,
            "pose_detected": pose_result.detected,
            "shuttle_detected": shuttle_det.detected,
            "processing_ms": round((time.time() - t0) * 1000, 1),
        }

        return bytes(jpeg_out), hud

    def cleanup(self) -> None:
        self.pose.close()
        end_session(self.session_id)


def _draw_shot_label(frame: np.ndarray, label: str) -> None:
    """Draw a large shot label in the centre of the frame."""
    h, w = frame.shape[:2]
    display = f"{ShotLabel(label).emoji} {label}"
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = min(w, h) / 400.0
    thickness = max(2, int(scale * 2))
    (tw, th), _ = cv2.getTextSize(display, font, scale, thickness)
    x = (w - tw) // 2
    y = int(h * 0.15)

    # Background pill
    cv2.rectangle(frame, (x - 12, y - th - 8), (x + tw + 12, y + 8),
                  (0, 0, 0), -1)
    cv2.rectangle(frame, (x - 12, y - th - 8), (x + tw + 12, y + 8),
                  (0, 229, 160), 2)
    cv2.putText(frame, display, (x, y), font, scale, (0, 229, 160), thickness, cv2.LINE_AA)


# ── WebSocket endpoint ───────────────────────────────────────────────────────

@router.websocket("/ws/stream")
async def stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_id = create_session(mode="live")
    pipeline = Pipeline(session_id)

    # Inform client of session ID
    await websocket.send_text(json.dumps({
        "type": "session_start",
        "session_id": session_id,
    }))

    loop = asyncio.get_event_loop()

    try:
        while True:
            jpeg_bytes = await websocket.receive_bytes()

            # Run blocking pipeline in thread pool to avoid blocking async loop
            annotated_jpeg, hud = await loop.run_in_executor(
                None, pipeline.process, jpeg_bytes
            )

            # Send annotated frame
            await websocket.send_bytes(annotated_jpeg)

            # Send HUD JSON
            await websocket.send_text(json.dumps(hud))

    except WebSocketDisconnect:
        pipeline.cleanup()
        print(f"[Stream] Session {session_id} ended.")
    except Exception as e:
        print(f"[Stream] Error in session {session_id}: {e}")
        pipeline.cleanup()
