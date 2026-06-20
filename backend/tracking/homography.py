"""
Court homography — maps pixel coordinates to real-world court metres.

Usage:
  1. User taps 4 corners (TL→TR→BR→BL) and 2 net posts via the calibration UI.
  2. Call calibrate(image_pts, net_pts) to compute and save the homography.
  3. Call pixel_to_court(px, py) to convert any pixel to (x_m, y_m).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

CALIB_PATH = Path(__file__).parent.parent / "data" / "calibration.json"

COURT_WIDTH_M = 5.18
COURT_LENGTH_M = 13.40

COURT_CORNERS_REAL = np.array([
    [0.0,           0.0          ],
    [COURT_WIDTH_M, 0.0          ],
    [COURT_WIDTH_M, COURT_LENGTH_M],
    [0.0,           COURT_LENGTH_M],
], dtype=np.float32)

NET_Y_REAL = COURT_LENGTH_M / 2


class CourtCalibrator:
    def __init__(self):
        self._H: Optional[np.ndarray] = None
        self._pixels_per_metre: Optional[float] = None
        self._load()

    def _load(self) -> None:
        if CALIB_PATH.exists():
            try:
                data = json.loads(CALIB_PATH.read_text())
                self._H = np.array(data["H"], dtype=np.float64)
                self._pixels_per_metre = data["pixels_per_metre"]
                log.info("Calibration loaded from %s", CALIB_PATH)
            except Exception:
                log.exception("Failed to load calibration from %s", CALIB_PATH)

    def _save(self) -> None:
        CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        CALIB_PATH.write_text(json.dumps({
            "H": self._H.tolist(),
            "pixels_per_metre": self._pixels_per_metre,
        }, indent=2))
        log.info("Calibration saved to %s", CALIB_PATH)

    def calibrate(
        self,
        corner_pts: list[tuple[float, float]],
        net_pts: list[tuple[float, float]],
    ) -> dict:
        image_pts = np.array(corner_pts, dtype=np.float32)
        H, _ = cv2.findHomography(image_pts, COURT_CORNERS_REAL, cv2.RANSAC)

        if H is None:
            raise ValueError("Homography computation failed — check that corners are correct")

        self._H = H
        px1, px2 = np.array(net_pts[0]), np.array(net_pts[1])
        self._pixels_per_metre = float(np.linalg.norm(px2 - px1)) / COURT_WIDTH_M
        self._save()

        return {
            "pixels_per_metre": round(self._pixels_per_metre, 2),
            "court_width_m": COURT_WIDTH_M,
            "court_length_m": COURT_LENGTH_M,
            "homography": self._H.tolist(),
        }

    def reset(self) -> None:
        self._H = None
        self._pixels_per_metre = None

    def pixel_to_court(self, px: float, py: float) -> Optional[tuple[float, float]]:
        if self._H is None:
            return None
        pt = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self._H)
        x_m = float(np.clip(transformed[0][0][0], 0.0, COURT_WIDTH_M))
        y_m = float(np.clip(transformed[0][0][1], 0.0, COURT_LENGTH_M))
        return (round(x_m, 3), round(y_m, 3))

    @property
    def is_calibrated(self) -> bool:
        return self._H is not None

    @property
    def pixels_per_metre(self) -> Optional[float]:
        return self._pixels_per_metre

    def draw_court_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.is_calibrated:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        margin = 10
        court_h = 120
        court_w = int(court_h * COURT_WIDTH_M / COURT_LENGTH_M)
        x0, y0 = w - court_w - margin, h - court_h - margin

        overlay = frame_bgr.copy()
        cv2.rectangle(overlay, (x0 - 4, y0 - 4),
                      (x0 + court_w + 4, y0 + court_h + 4), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame_bgr, 0.4, 0, frame_bgr)
        cv2.rectangle(frame_bgr, (x0, y0), (x0 + court_w, y0 + court_h), (0, 229, 160), 1)
        net_y = y0 + court_h // 2
        cv2.line(frame_bgr, (x0, net_y), (x0 + court_w, net_y), (255, 200, 0), 2)
        return frame_bgr
