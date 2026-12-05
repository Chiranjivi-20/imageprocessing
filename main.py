"""Purpose: Exposes the FastAPI HTTP and WebSocket endpoints used by the frontend to stream webcam frames and redact uploaded videos."""
import asyncio
import json
import os
import tempfile

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import ValidationError

from .config import AnonymizerConfig
from .pipeline import Anonymizer
from .tracker import RegionTracker

app = FastAPI(title="Dynamic Video Anonymizer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173")],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config/defaults")
def defaults():
    return AnonymizerConfig().model_dump()


def _decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    """Binary message in = JPEG frame. Reply = JSON stats (text) then JPEG (binary).
    Text message in = JSON {"type": "config", ...fields} or {"type": "reset"}."""
    await ws.accept()
    anon = Anonymizer()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                    if data.get("type") == "reset":
                        anon.reset()
                    elif data.get("type") == "config":
                        data.pop("type")
                        anon.update_config(**data)
                    elif data.get("type") == "toggle_exclusion":
                        track_id = data.get("track_id")
                        if isinstance(track_id, bool) or not isinstance(track_id, int):
                            raise ValueError("Invalid region id.")
                        if not anon.toggle_exclusion(track_id):
                            raise ValueError("That region is no longer available.")
                except (ValueError, ValidationError) as e:
                    await ws.send_text(json.dumps({"error": str(e)}))
                continue
            frame = _decode(msg["bytes"])
            if frame is None:
                continue
            out, stats = await asyncio.to_thread(anon.process, frame)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, anon.config.jpeg_quality])
            if ok:
                await ws.send_text(json.dumps(stats))
                await ws.send_bytes(buf.tobytes())
    except WebSocketDisconnect:
        pass


def _track_manual_regions(src: str, regions: list, fps: float, frame_count: int, width: int, height: int):
    trajectories = {}
    for region_index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise ValueError("Each manual region must be an object.")
        try:
            x, y, w, h = (float(region[key]) for key in ("x", "y", "width", "height"))
            timestamp = float(region["time"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Manual regions require numeric x, y, width, height, and time.") from exc
        if (
            not all(np.isfinite(value) for value in (x, y, w, h, timestamp))
            or x < 0 or y < 0 or w <= 0 or h <= 0
            or x + w > 1 or y + h > 1 or timestamp < 0
        ):
            raise ValueError("Manual region coordinates and time are out of range.")

        start_frame = min(int(timestamp * fps), frame_count - 1)
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise ValueError("Could not read the selected video frame.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tracker = RegionTracker()
        box = (x * width, y * height, w * width, h * height)
        track_id = tracker.add_manual_track(gray, box)
        trajectory = trajectories.setdefault(start_frame, [])
        trajectory.append(tracker.tracks[-1].box.copy())

        for frame_index in range(start_frame + 1, frame_count):
            ok, frame = cap.read()
            if not ok:
                break
            tracker.track(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            tracked = next((track for track in tracker.tracks if track.id == track_id), None)
            if tracked is not None:
                trajectories.setdefault(frame_index, []).append(tracked.box.copy())
        cap.release()
    return trajectories


def _process_file(src: str, dst: str, cfg: AnonymizerConfig, manual_regions: list | None = None):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0 or frame_count <= 0:
        raise ValueError("Could not read the video dimensions or frame count.")
    trajectories = _track_manual_regions(src, manual_regions or [], fps, frame_count, w, h)
    cap = cv2.VideoCapture(src)
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    anon = Anonymizer(cfg)
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, _ = anon.process(frame, trajectories.get(frame_index, []))
        writer.write(out)
        frame_index += 1
    cap.release()
    writer.release()


@app.post("/api/process-video")
async def process_video(
    file: UploadFile = File(...),
    config: str = "{}",
    manual_regions: str = Form("[]"),
):
    try:
        cfg = AnonymizerConfig.model_validate(json.loads(config))
        regions = json.loads(manual_regions)
        if not isinstance(regions, list):
            raise ValueError("Manual regions must be a list.")
    except (ValueError, ValidationError) as e:
        raise HTTPException(422, f"Invalid config: {e}")
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "in" + (os.path.splitext(file.filename or "")[1] or ".mp4"))
    dst = os.path.join(tmp, "out.mp4")
    with open(src, "wb") as f:
        f.write(await file.read())
    try:
        await asyncio.to_thread(_process_file, src, dst, cfg, regions)
    except ValueError as e:
        raise HTTPException(422, f"Invalid manual region: {e}") from e
    if not os.path.exists(dst) or os.path.getsize(dst) == 0:
        raise HTTPException(400, "Could not read that video file.")
    return FileResponse(dst, media_type="video/mp4", filename="anonymized.mp4")
