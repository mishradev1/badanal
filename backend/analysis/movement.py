"""
Player movement analytics.

  - Accumulates court positions to compute total distance covered.
  - Maintains a 6×13 heatmap grid (court columns × rows) counting dwell frames.
  - Generates a heatmap image (PNG bytes) on demand.
"""
from __future__ import annotations

import io
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from ..tracking.homography import COURT_WIDTH_M, COURT_LENGTH_M

GRID_COLS = 6   # across the court
GRID_ROWS = 13  # along the court


class MovementAnalyser:
    def __init__(self):
        self._grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        self._positions: list[tuple[float, float]] = []   # (x_m, y_m)
        self._total_distance_m: float = 0.0

    def update(self, court_x: Optional[float], court_y: Optional[float]) -> float:
        """Update with new court position. Returns total distance so far."""
        if court_x is None or court_y is None:
            return self._total_distance_m

        pos = (court_x, court_y)

        # Distance
        if self._positions:
            prev = self._positions[-1]
            d = ((pos[0] - prev[0]) ** 2 + (pos[1] - prev[1]) ** 2) ** 0.5
            self._total_distance_m += d

        self._positions.append(pos)

        # Heatmap grid
        col = int(court_x / COURT_WIDTH_M * GRID_COLS)
        row = int(court_y / COURT_LENGTH_M * GRID_ROWS)
        col = min(col, GRID_COLS - 1)
        row = min(row, GRID_ROWS - 1)
        self._grid[row, col] += 1

        return self._total_distance_m

    @property
    def total_distance_m(self) -> float:
        return round(self._total_distance_m, 2)

    @property
    def grid(self) -> np.ndarray:
        return self._grid.copy()

    def heatmap_png(self) -> bytes:
        """Render the court heatmap as PNG bytes for the dashboard."""
        fig, ax = plt.subplots(figsize=(4, 8), facecolor="#0a0a14")
        ax.set_facecolor("#0a0a14")

        # Normalised heatmap
        data = self._grid.astype(float)
        if data.max() > 0:
            data /= data.max()

        im = ax.imshow(
            data, cmap="hot", origin="upper",
            extent=[0, COURT_WIDTH_M, COURT_LENGTH_M, 0],
            alpha=0.8, vmin=0, vmax=1,
        )

        # Court lines
        lc = "#00e5a0"
        lw = 1.2
        # Outer boundary
        ax.add_patch(patches.Rectangle(
            (0, 0), COURT_WIDTH_M, COURT_LENGTH_M,
            linewidth=lw, edgecolor=lc, facecolor="none"
        ))
        # Net
        ax.axhline(y=COURT_LENGTH_M / 2, color="yellow", linewidth=2, alpha=0.9)
        # Service lines (1.98m from net on each side)
        for y in [COURT_LENGTH_M / 2 - 1.98, COURT_LENGTH_M / 2 + 1.98]:
            ax.axhline(y=y, color=lc, linewidth=0.8, alpha=0.6)

        ax.set_xlim(0, COURT_WIDTH_M)
        ax.set_ylim(COURT_LENGTH_M, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Court Coverage", color="white", fontsize=11, pad=6)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label="Dwell density").ax.yaxis.label.set_color("white")

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    def summary(self) -> dict:
        return {
            "distance_m": self.total_distance_m,
            "positions": self._positions[-500:],  # last 500 positions for rendering
            "grid": self._grid.tolist(),
        }

    def reset(self) -> None:
        self._grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        self._positions.clear()
        self._total_distance_m = 0.0
