"""
FastAPI application entry point.

Run with:
  uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import logging
import logging.config
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routers import stream as stream_router
from .routers import sessions as sessions_router
from .routers import calibration as calibration_router
from .tracking.homography import CourtCalibrator
from .data.db import frame_writer

logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {"format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"},
    },
    "handlers": {
        "console": {"class": "logging.StreamHandler", "formatter": "default"},
    },
    "root": {"level": "INFO", "handlers": ["console"]},
})

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("BadAnal starting up")
    yield
    log.info("BadAnal shutting down — flushing frame writer")
    frame_writer.stop()


app = FastAPI(
    title="BadAnal — Badminton Analytics",
    version="1.0.0",
    description="Real-time badminton performance analyser",
    lifespan=lifespan,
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

stream_router.set_calibrator(calibrator)
calibration_router.set_calibrator(calibrator)

# ── Routers ──────────────────────────────────────────────────────────────────

app.include_router(stream_router.router)
app.include_router(sessions_router.router)
app.include_router(calibration_router.router)

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "calibrated": calibrator.is_calibrated,
        "pixels_per_metre": calibrator.pixels_per_metre,
    }

# ── Static frontend files (mounted last — greedy catch-all at "/") ───────────

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
