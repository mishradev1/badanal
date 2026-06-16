"""
Sessions API — list, get stats, trigger review render, serve annotated video.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ..data.db import (
    list_sessions, get_session, get_session_stats, end_session, frame_writer
)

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
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    stats = get_session_stats(session_id)
    return {"session": session, "stats": stats}


@router.post("/{session_id}/end")
async def end_session_endpoint(session_id: str) -> dict:
    end_session(session_id)
    return {"status": "ended", "session_id": session_id}


@router.get("/{session_id}/heatmap")
async def get_heatmap(session_id: str):
    """Generate and return the court heatmap PNG for a session."""
    from ..data.db import get_connection
    from ..analysis.movement import MovementAnalyser

    conn = get_connection()
    rows = conn.execute(
        "SELECT player_court_x, player_court_y FROM frames WHERE session_id = ?",
        (session_id,),
    ).fetchall()
    conn.close()

    analyser = MovementAnalyser()
    for row in rows:
        analyser.update(row["player_court_x"], row["player_court_y"])

    png_bytes = analyser.heatmap_png()
    return JSONResponse(
        content={"error": "no positions"},
        status_code=404,
    ) if not rows else __import__("fastapi").responses.Response(
        content=png_bytes, media_type="image/png"
    )


@router.post("/{session_id}/render")
async def render_video(session_id: str, background_tasks: BackgroundTasks) -> dict:
    """Trigger background annotated MP4 render for a session."""
    session = get_session(session_id)
    if not session:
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
    """Stub for the background render job (review_render.py integration)."""
    await asyncio.sleep(0)  # yield to event loop
    print(f"[Render] Starting render for session {session_id} → {output_path}")
    # Actual render is handled by review_render.py in a subprocess
