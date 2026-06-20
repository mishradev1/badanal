"""
Shuttle tracker — MOG2 blob detection with optional TrackNetV2 upgrade.

Returns ShuttleDetection per frame and maintains a 30-frame trajectory deque.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

WEIGHTS_DIR = Path(__file__).parent.parent.parent / "models" / "tracknet_weights"


@dataclass
class ShuttleDetection:
    x: Optional[float]
    y: Optional[float]
    confidence: float
    detected: bool


class _BlobTracker:
    def __init__(self):
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=40, detectShadows=False
        )
        params = cv2.SimpleBlobDetector_Params()
        params.filterByColor = True
        params.blobColor = 255
        params.filterByArea = True
        params.minArea = 8
        params.maxArea = 600
        params.filterByCircularity = True
        params.minCircularity = 0.4
        params.filterByConvexity = False
        params.filterByInertia = False
        self._detector = cv2.SimpleBlobDetector_create(params)

    def detect(self, frame_bgr: np.ndarray) -> ShuttleDetection:
        fg_mask = self._bg.apply(frame_bgr)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        combined = cv2.bitwise_and(fg_mask, bright)

        keypoints = self._detector.detect(combined)
        if not keypoints:
            return ShuttleDetection(None, None, 0.0, False)

        kp = max(keypoints, key=lambda k: k.size)
        return ShuttleDetection(
            x=float(kp.pt[0]),
            y=float(kp.pt[1]),
            confidence=min(1.0, kp.size / 20.0),
            detected=True,
        )


class ShuttleTracker:
    HISTORY_LEN = 30

    def __init__(self):
        self._tracker = _BlobTracker()
        self._history: deque[ShuttleDetection] = deque(maxlen=self.HISTORY_LEN)

        if WEIGHTS_DIR.exists() and any(WEIGHTS_DIR.glob("*.pt")):
            log.info("TrackNetV2 weights found but inference not yet implemented — using blob fallback")
        else:
            log.info("ShuttleTracker using MOG2 blob detection")

    def detect(self, frame_bgr: np.ndarray) -> ShuttleDetection:
        det = self._tracker.detect(frame_bgr)
        self._history.append(det)
        return det

    def draw_trajectory(self, frame_bgr: np.ndarray) -> np.ndarray:
        detections = [d for d in self._history if d.detected]
        if len(detections) < 2:
            return frame_bgr

        n = len(detections)
        for i in range(1, n):
            alpha = i / n
            color = (0, int(alpha * 255), 255)
            thickness = max(1, int(alpha * 4))
            p1 = (int(detections[i - 1].x), int(detections[i - 1].y))
            p2 = (int(detections[i].x), int(detections[i].y))
            cv2.line(frame_bgr, p1, p2, color, thickness, cv2.LINE_AA)

        latest = detections[-1]
        cv2.circle(frame_bgr, (int(latest.x), int(latest.y)), 6, (0, 255, 255), -1, cv2.LINE_AA)
        return frame_bgr

    @property
    def history(self) -> list[ShuttleDetection]:
        return list(self._history)
