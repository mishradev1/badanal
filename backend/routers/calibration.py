"""
Court calibration API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..tracking.homography import CourtCalibrator

router = APIRouter(prefix="/api/calibration", tags=["calibration"])

# Shared calibrator instance (injected via app state in main.py)
_calibrator: CourtCalibrator = None  # type: ignore


def set_calibrator(cal: CourtCalibrator) -> None:
    global _calibrator
    _calibrator = cal


class CalibrationRequest(BaseModel):
    corner_pts: list[tuple[float, float]]  # 4 points TL,TR,BR,BL
    net_pts: list[tuple[float, float]]     # 2 net post pixel positions


class CalibrationStatus(BaseModel):
    calibrated: bool
    pixels_per_metre: float | None


@router.post("/")
async def save_calibration(body: CalibrationRequest) -> dict:
    try:
        result = _calibrator.calibrate(body.corner_pts, body.net_pts)
        return {"status": "ok", **result}
    except (ValueError, AssertionError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/status")
async def calibration_status() -> CalibrationStatus:
    return CalibrationStatus(
        calibrated=_calibrator.is_calibrated,
        pixels_per_metre=_calibrator.pixels_per_metre,
    )


@router.delete("/")
async def reset_calibration() -> dict:
    from pathlib import Path
    from ..tracking.homography import CALIB_PATH
    if CALIB_PATH.exists():
        CALIB_PATH.unlink()
    _calibrator.__init__()
    return {"status": "cleared"}
