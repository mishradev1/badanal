"""
Court homography — maps pixel coordinates to real-world court metres.

Usage:
  1. User taps 4 corners (TL→TR→BR→BL) and 2 net posts via the calibration UI.
  2. Call calibrate(image_pts, net_pts) to compute and save the homography.
  3. Call pixel_to_court(px, py) to convert any pixel to (x_m, y_m).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

CALIB_PATH = Path(__file__).parent.parent / "data" / "calibration.json"

# Real-world court coordinates (metres) — singles badminton court
# Origin = top-left corner when viewed from behind the baseline
# X-axis: across the court (net width direction)
# Y-axis: along the court (baseline to baseline)
COURT_WIDTH_M = 5.18   # net width (singles)
COURT_LENGTH_M = 13.40  # baseline to baseline

COURT_CORNERS_REAL = np.array([
    [0.0,           0.0          ],   # TL
    [COURT_WIDTH_M, 0.0          ],   # TR
    [COURT_WIDTH_M, COURT_LENGTH_M],  # BR
    [0.0,           COURT_LENGTH_M],  # BL
], dtype=np.float32)

NET_Y_REAL = COURT_LENGTH_M / 2  # net is at the midpoint


class CourtCalibrator:
    def __init__(self):
        self._H: Optional[np.ndarray] = None          # 3×3 homography matrix
        self._pixels_per_metre: Optional[float] = None
        self._load()

    # ── Persistence ─────────────────────────────────────────────────────────

    def _load(self) -> None:
        if CALIB_PATH.exists():
            try:
                data = json.loads(CALIB_PATH.read_text())
                self._H = np.array(data["H"], dtype=np.float64)
                self._pixels_per_metre = data["pixels_per_metre"]
                print(f"[Calibration] Loaded from {CALIB_PATH}")
            except Exception as e:
                print(f"[Calibration] Load failed: {e}")

    def _save(self) -> None:
        CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "H": self._H.tolist(),
            "pixels_per_metre": self._pixels_per_metre,
        }
        CALIB_PATH.write_text(json.dumps(data, indent=2))
        print(f"[Calibration] Saved to {CALIB_PATH}")

    # ── Calibration ──────────────────────────────────────────────────────────

    def calibrate(
        self,
        corner_pts: list[tuple[float, float]],  # 4 points: TL, TR, BR, BL
        net_pts: list[tuple[float, float]],      # 2 points: left post, right post
    ) -> dict:
        """
        Compute homography from image corner clicks and save calibration.
        Returns a summary dict.
        """
        assert len(corner_pts) == 4, "Need exactly 4 corner points"
        assert len(net_pts) == 2,    "Need exactly 2 net post points"

        image_pts = np.array(corner_pts, dtype=np.float32)
        self._H, mask = cv2.findHomography(image_pts, COURT_CORNERS_REAL, cv2.RANSAC)

        if self._H is None:
            raise ValueError("Homography computation failed — check that corners are correct")

        # Pixels-per-metre from net width
        px1 = np.array(net_pts[0])
        px2 = np.array(net_pts[1])
        net_px_width = float(np.linalg.norm(px2 - px1))
        self._pixels_per_metre = net_px_width / COURT_WIDTH_M

        self._save()

        return {
            "pixels_per_metre": round(self._pixels_per_metre, 2),
            "court_width_m": COURT_WIDTH_M,
            "court_length_m": COURT_LENGTH_M,
            "homography": self._H.tolist(),
        }

    # ── Transform ────────────────────────────────────────────────────────────

    def pixel_to_court(self, px: float, py: float) -> Optional[tuple[float, float]]:
        """Convert pixel coordinate to court metres. Returns None if not calibrated."""
        if self._H is None:
            return None
        pt = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self._H)
        x_m, y_m = float(transformed[0][0][0]), float(transformed[0][0][1])
        # Clamp to court bounds
        x_m = max(0.0, min(COURT_WIDTH_M, x_m))
        y_m = max(0.0, min(COURT_LENGTH_M, y_m))
        return (round(x_m, 3), round(y_m, 3))

    @property
    def is_calibrated(self) -> bool:
        return self._H is not None

    @property
    def pixels_per_metre(self) -> Optional[float]:
        return self._pixels_per_metre

    def draw_court_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw a mini court diagram in the corner of the frame."""
        if not self.is_calibrated:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        margin = 10
        court_h = 120
        court_w = int(court_h * COURT_WIDTH_M / COURT_LENGTH_M)
        x0, y0 = w - court_w - margin, h - court_h - margin

        overlay = frame_bgr.copy()
        cv2.rectangle(overlay, (x0 - 4, y0 - 4),
                      (x0 + court_w + 4, y0 + court_h + 4),
                      (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame_bgr, 0.4, 0, frame_bgr)

        # Court outline
        cv2.rectangle(frame_bgr, (x0, y0), (x0 + court_w, y0 + court_h),
                      (0, 229, 160), 1)
        # Net
        net_y = y0 + court_h // 2
        cv2.line(frame_bgr, (x0, net_y), (x0 + court_w, net_y), (255, 200, 0), 2)

        return frame_bgr
