"""
Court calibration API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, field_validator

from ..tracking.homography import CourtCalibrator, CALIB_PATH

router = APIRouter(prefix="/api/calibration", tags=["calibration"])

_calibrator: CourtCalibrator = None  # type: ignore


def set_calibrator(cal: CourtCalibrator) -> None:
    global _calibrator
    _calibrator = cal


class CalibrationRequest(BaseModel):
    corner_pts: list[tuple[float, float]]
    net_pts: list[tuple[float, float]]

    @field_validator("corner_pts")
    @classmethod
    def validate_corners(cls, v: list) -> list:
        if len(v) != 4:
            raise ValueError("Exactly 4 corner points required (TL, TR, BR, BL)")
        return v

    @field_validator("net_pts")
    @classmethod
    def validate_net(cls, v: list) -> list:
        if len(v) != 2:
            raise ValueError("Exactly 2 net post points required")
        return v


class CalibrationStatus(BaseModel):
    calibrated: bool
    pixels_per_metre: float | None


@router.post("/")
async def save_calibration(body: CalibrationRequest) -> dict:
    try:
        result = _calibrator.calibrate(body.corner_pts, body.net_pts)
        return {"status": "ok", **result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/status")
async def calibration_status() -> CalibrationStatus:
    return CalibrationStatus(
        calibrated=_calibrator.is_calibrated,
        pixels_per_metre=_calibrator.pixels_per_metre,
    )


@router.delete("/")
async def reset_calibration() -> dict:
    if CALIB_PATH.exists():
        CALIB_PATH.unlink()
    _calibrator.reset()
    return {"status": "cleared"}
