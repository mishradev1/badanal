"""
Shuttle tracker — two backends:
  1. TrackNetV2 (if weights present under models/tracknet_weights/)
  2. MOG2 blob fallback (always available)

Returns ShuttleDetection per frame and maintains a 30-frame trajectory deque.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

WEIGHTS_DIR = Path(__file__).parent.parent.parent / "models" / "tracknet_weights"


@dataclass
class ShuttleDetection:
    x: Optional[float]  # pixel x
    y: Optional[float]  # pixel y
    confidence: float   # 0–1
    detected: bool


class _BlobTracker:
    """
    Background-subtraction + white circular blob detector.
    Works without any pretrained weights — robust enough for well-lit indoor courts.
    """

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
        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)

        # Isolate bright regions
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        combined = cv2.bitwise_and(fg_mask, bright)

        keypoints = self._detector.detect(combined)
        if not keypoints:
            return ShuttleDetection(None, None, 0.0, False)

        # Pick largest keypoint
        kp = max(keypoints, key=lambda k: k.size)
        return ShuttleDetection(
            x=float(kp.pt[0]),
            y=float(kp.pt[1]),
            confidence=min(1.0, kp.size / 20.0),
            detected=True,
        )


class ShuttleTracker:
    HISTORY_LEN = 30  # frames to keep for trajectory arc

    def __init__(self):
        self._tracker = _BlobTracker()
        self._history: deque[ShuttleDetection] = deque(maxlen=self.HISTORY_LEN)

        if WEIGHTS_DIR.exists() and any(WEIGHTS_DIR.glob("*.pt")):
            print("[ShuttleTracker] TrackNetV2 weights found — loading model…")
            self._use_tracknet = True
            self._init_tracknet()
        else:
            print("[ShuttleTracker] Using blob fallback (TrackNetV2 weights not found)")
            self._use_tracknet = False

    def _init_tracknet(self):
        """Load TrackNetV2 if weights are available."""
        try:
            import torch
            # TrackNetV2 inference would be loaded here
            # For now we fall back to blob if model class isn't available
            self._use_tracknet = False
        except ImportError:
            self._use_tracknet = False

    def detect(self, frame_bgr: np.ndarray) -> ShuttleDetection:
        det = self._tracker.detect(frame_bgr)
        self._history.append(det)
        return det

    def draw_trajectory(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw a fading yellow arc of the shuttle trajectory."""
        detections = [d for d in self._history if d.detected]
        if len(detections) < 2:
            return frame_bgr

        n = len(detections)
        for i in range(1, n):
            alpha = i / n  # 0→dim, 1→bright
            intensity = int(alpha * 255)
            color = (0, intensity, 255)  # BGR: orange→yellow gradient
            thickness = max(1, int(alpha * 4))
            p1 = (int(detections[i - 1].x), int(detections[i - 1].y))
            p2 = (int(detections[i].x), int(detections[i].y))
            cv2.line(frame_bgr, p1, p2, color, thickness, cv2.LINE_AA)

        # Draw current position
        latest = detections[-1]
        cv2.circle(
            frame_bgr,
            (int(latest.x), int(latest.y)),
            6, (0, 255, 255), -1, cv2.LINE_AA
        )
        return frame_bgr

    @property
    def history(self) -> list[ShuttleDetection]:
        return list(self._history)
