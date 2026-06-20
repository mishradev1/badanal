"""
SQLite database layer (WAL mode, thread-local connections).
Schema:
  sessions  — one row per recording session
  frames    — one row per processed frame
"""
import sqlite3
import logging
import threading
import queue
import time
import uuid
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "sessions.db"

_local = threading.local()


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          TEXT PRIMARY KEY,
            started_at  INTEGER NOT NULL,
            ended_at    INTEGER,
            mode        TEXT NOT NULL DEFAULT 'live',
            video_path  TEXT,
            notes       TEXT
        );

        CREATE TABLE IF NOT EXISTS frames (
            session_id        TEXT    NOT NULL,
            frame_num         INTEGER NOT NULL,
            timestamp_ms      INTEGER NOT NULL,
            keypoints_json    TEXT,
            shuttle_x         REAL,
            shuttle_y         REAL,
            shuttle_speed_kmh REAL,
            shot_label        TEXT,
            player_court_x    REAL,
            player_court_y    REAL,
            PRIMARY KEY (session_id, frame_num),
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        );

        CREATE INDEX IF NOT EXISTS idx_frames_session
            ON frames (session_id);
    """)
    conn.commit()


def get_connection() -> sqlite3.Connection:
    """Return a per-thread SQLite connection, creating it on first use."""
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        _init_db(conn)
        _local.conn = conn
    return conn


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def create_session(mode: str = "live", video_path: Optional[str] = None) -> str:
    session_id = str(uuid.uuid4())
    conn = get_connection()
    conn.execute(
        "INSERT INTO sessions (id, started_at, mode, video_path) VALUES (?, ?, ?, ?)",
        (session_id, int(time.time() * 1000), mode, video_path),
    )
    conn.commit()
    return session_id


def end_session(session_id: str) -> None:
    conn = get_connection()
    conn.execute(
        "UPDATE sessions SET ended_at = ? WHERE id = ?",
        (int(time.time() * 1000), session_id),
    )
    conn.commit()


def list_sessions() -> list[dict]:
    rows = get_connection().execute(
        "SELECT * FROM sessions ORDER BY started_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def get_session(session_id: str) -> Optional[dict]:
    row = get_connection().execute(
        "SELECT * FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    return dict(row) if row else None


def get_session_stats(session_id: str) -> dict:
    frames = [
        dict(f) for f in get_connection().execute(
            "SELECT * FROM frames WHERE session_id = ? ORDER BY frame_num",
            (session_id,),
        ).fetchall()
    ]

    if not frames:
        return {"frame_count": 0}

    shot_counts: dict[str, int] = {}
    speeds: list[float] = []
    positions: list[tuple[float, float]] = []

    for f in frames:
        if f["shot_label"]:
            shot_counts[f["shot_label"]] = shot_counts.get(f["shot_label"], 0) + 1
        if f["shuttle_speed_kmh"] and f["shuttle_speed_kmh"] > 0:
            speeds.append(f["shuttle_speed_kmh"])
        if f["player_court_x"] is not None and f["player_court_y"] is not None:
            positions.append((f["player_court_x"], f["player_court_y"]))

    distance = 0.0
    for i in range(1, len(positions)):
        dx = positions[i][0] - positions[i - 1][0]
        dy = positions[i][1] - positions[i - 1][1]
        distance += (dx ** 2 + dy ** 2) ** 0.5

    return {
        "frame_count": len(frames),
        "shot_counts": shot_counts,
        "speeds": speeds,
        "max_speed": max(speeds) if speeds else 0,
        "avg_speed": sum(speeds) / len(speeds) if speeds else 0,
        "distance_m": round(distance, 2),
        "positions": positions,
    }


# ---------------------------------------------------------------------------
# Background frame writer (non-blocking)
# ---------------------------------------------------------------------------

_INSERT_SQL = """INSERT OR REPLACE INTO frames
   (session_id, frame_num, timestamp_ms,
    keypoints_json, shuttle_x, shuttle_y,
    shuttle_speed_kmh, shot_label,
    player_court_x, player_court_y)
   VALUES (?,?,?,?,?,?,?,?,?,?)"""


class FrameWriter:
    """Batches frame inserts so DB writes don't block the processing loop."""

    BATCH_SIZE = 30
    FLUSH_INTERVAL = 0.5  # seconds

    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def write(
        self,
        session_id: str,
        frame_num: int,
        timestamp_ms: int,
        keypoints_json: Optional[str] = None,
        shuttle_x: Optional[float] = None,
        shuttle_y: Optional[float] = None,
        shuttle_speed_kmh: Optional[float] = None,
        shot_label: Optional[str] = None,
        player_court_x: Optional[float] = None,
        player_court_y: Optional[float] = None,
    ) -> None:
        self._queue.put((
            session_id, frame_num, timestamp_ms,
            keypoints_json, shuttle_x, shuttle_y,
            shuttle_speed_kmh, shot_label,
            player_court_x, player_court_y,
        ))

    def _worker(self) -> None:
        conn = get_connection()
        batch: list = []
        last_flush = time.time()

        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.1)
                batch.append(item)
            except queue.Empty:
                pass

            if batch and (
                len(batch) >= self.BATCH_SIZE
                or time.time() - last_flush >= self.FLUSH_INTERVAL
            ):
                try:
                    conn.executemany(_INSERT_SQL, batch)
                    conn.commit()
                except Exception:
                    log.exception("FrameWriter DB error")
                batch.clear()
                last_flush = time.time()

        if batch:
            try:
                conn.executemany(_INSERT_SQL, batch)
                conn.commit()
            except Exception:
                log.exception("FrameWriter final flush error")
        conn.close()
        _local.conn = None

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


# Global writer instance (started on import)
frame_writer = FrameWriter()
