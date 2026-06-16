"""
FastAPI application entry point.

Run with:
  uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routers import stream as stream_router
from .routers import sessions as sessions_router
from .routers import calibration as calibration_router
from .tracking.homography import CourtCalibrator

# ── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="BadAnal — Badminton Analytics",
    version="1.0.0",
    description="Real-time badminton performance analyser",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared state ─────────────────────────────────────────────────────────────

calibrator = CourtCalibrator()

# Inject calibrator into routers
stream_router.set_calibrator(calibrator)
calibration_router.set_calibrator(calibrator)

# ── Routers ──────────────────────────────────────────────────────────────────

app.include_router(stream_router.router)
app.include_router(sessions_router.router)
app.include_router(calibration_router.router)

# ── Static frontend files ────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "calibrated": calibrator.is_calibrated,
        "pixels_per_metre": calibrator.pixels_per_metre,
    }
