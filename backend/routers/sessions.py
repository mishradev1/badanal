"""
Sessions API — list, get stats, trigger review render, serve annotated video.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, Response

from ..data.db import list_sessions, get_session, get_session_stats, end_session
from ..analysis.movement import MovementAnalyser

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@router.get("/")
async def get_sessions() -> list[dict]:
    return list_sessions()


@router.get("/{session_id}")
async def get_session_detail(session_id: str) -> dict:
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.get("/{session_id}/stats")
async def get_session_stats_endpoint(session_id: str) -> dict:
    if not get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session": get_session(session_id), "stats": get_session_stats(session_id)}


@router.post("/{session_id}/end")
async def end_session_endpoint(session_id: str) -> dict:
    end_session(session_id)
    return {"status": "ended", "session_id": session_id}


@router.get("/{session_id}/heatmap")
async def get_heatmap(session_id: str):
    from ..data.db import get_connection

    rows = get_connection().execute(
        "SELECT player_court_x, player_court_y FROM frames WHERE session_id = ?",
        (session_id,),
    ).fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail="No position data for this session")

    analyser = MovementAnalyser()
    for row in rows:
        analyser.update(row["player_court_x"], row["player_court_y"])

    return Response(content=analyser.heatmap_png(), media_type="image/png")


@router.post("/{session_id}/render")
async def render_video(session_id: str, background_tasks: BackgroundTasks) -> dict:
    if not get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")

    output_path = OUTPUT_DIR / f"{session_id}_annotated.mp4"
    background_tasks.add_task(_render_task, session_id, output_path)
    return {"status": "rendering", "output": str(output_path)}


@router.get("/{session_id}/video")
async def serve_video(session_id: str):
    output_path = OUTPUT_DIR / f"{session_id}_annotated.mp4"
    if not output_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Annotated video not found. POST to /render first."
        )
    return FileResponse(str(output_path), media_type="video/mp4")


async def _render_task(session_id: str, output_path: Path) -> None:
    await asyncio.sleep(0)
    log.info("Render task started for session %s → %s", session_id, output_path)
    # TODO: invoke ffmpeg subprocess to render annotated video frames
