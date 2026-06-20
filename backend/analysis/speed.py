"""
Shuttle speed estimator.

Converts pixel displacement to km/h using the calibrated pixels_per_metre
value from court calibration. Applies EMA smoothing and detects impact spikes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..tracking.shuttle import ShuttleDetection


@dataclass
class SpeedReading:
    speed_kmh: float          # smoothed speed
    raw_speed_kmh: float      # unsmoothed speed
    is_impact: bool           # True if spike detected (>30% increase over 3 frames)


class SpeedEstimator:
    EMA_ALPHA = 0.4            # smoothing factor (higher = more responsive)
    IMPACT_THRESHOLD = 0.30   # >30% speed increase = impact event
    MIN_IMPACT_SPEED = 20.0   # km/h — ignore very slow "impacts"

    def __init__(self, fps: float, pixels_per_metre: Optional[float] = None):
        self._fps = fps
        self._pixels_per_metre = pixels_per_metre
        self._ema_speed: float = 0.0
        self._speed_history: deque[float] = deque(maxlen=5)
        self._prev_pos: Optional[tuple[float, float]] = None

    def update_calibration(self, pixels_per_metre: float) -> None:
        self._pixels_per_metre = pixels_per_metre

    def update(self, detection: ShuttleDetection) -> SpeedReading:
        if not detection.detected or self._pixels_per_metre is None:
            self._prev_pos = None
            return SpeedReading(self._ema_speed, 0.0, False)

        cur_pos = (detection.x, detection.y)

        if self._prev_pos is None:
            self._prev_pos = cur_pos
            return SpeedReading(self._ema_speed, 0.0, False)

        # Pixel displacement per frame → m/s → km/h
        dx = cur_pos[0] - self._prev_pos[0]
        dy = cur_pos[1] - self._prev_pos[1]
        pixel_disp = (dx ** 2 + dy ** 2) ** 0.5
        raw_speed = (pixel_disp / self._pixels_per_metre) * self._fps * 3.6

        # EMA smoothing
        self._ema_speed = self.EMA_ALPHA * raw_speed + (1 - self.EMA_ALPHA) * self._ema_speed
        self._speed_history.append(self._ema_speed)

        # Impact spike detection (compare against 3 frames ago)
        is_impact = False
        if len(self._speed_history) >= 3:
            prev_speed = self._speed_history[-3]
            if (
                prev_speed > 0
                and (self._ema_speed - prev_speed) / prev_speed > self.IMPACT_THRESHOLD
                and self._ema_speed > self.MIN_IMPACT_SPEED
            ):
                is_impact = True

        self._prev_pos = cur_pos
        return SpeedReading(
            speed_kmh=round(self._ema_speed, 1),
            raw_speed_kmh=round(raw_speed, 1),
            is_impact=is_impact,
        )

    def reset(self) -> None:
        self._prev_pos = None
        self._ema_speed = 0.0
        self._speed_history.clear()
