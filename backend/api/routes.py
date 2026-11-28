"""FastAPI REST endpoints for stream control, video feed, analytics, config, and cameras."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.repository import TrafficRepository
from backend.utils.gpu_utils import get_gpu_telemetry
from backend.utils.video_source import (
    SUPPORTED_VIDEO_EXTENSIONS,
    SourceType,
    VideoSourceError,
    list_available_webcams,
    validate_source,
)
from config.settings import MODELS_DIR, VIDEOS_DIR, RuntimeConfig

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["traffic-monitor"])


# ------------------------------------------------------------------
# Request / Response Schemas
# ------------------------------------------------------------------
class StreamStartRequest(BaseModel):
    source_type: SourceType
    source_location: str
    reset_counters: bool = True


class CameraSourceCreate(BaseModel):
    camera_name: str = Field(min_length=1, max_length=128)
    source_type: SourceType
    source_url: str = Field(min_length=1, max_length=512)
    enabled: bool = True


class CameraSourceUpdate(BaseModel):
    camera_name: str | None = None
    source_type: SourceType | None = None
    source_url: str | None = None
    enabled: bool | None = None


# ------------------------------------------------------------------
# Health, Status & Live Feed
# ------------------------------------------------------------------
@router.get("/health")
def health_check(request: Request) -> dict:
    engine = request.app.state.engine
    gpu = get_gpu_telemetry(engine.detector.active_device if engine.detector else "auto").to_dict()
    return {
        "status": "ok",
        "detector_ready": engine.detector is not None,
        "detector_error": engine.detector_error,
        "gpu": gpu,
    }


@router.get("/stats/live")
def get_live_stats(request: Request) -> dict:
    return request.app.state.engine.get_live_stats()


@router.get("/video/feed")
def mjpeg_video_feed(request: Request) -> StreamingResponse:
    """Serve live annotated frames as an MJPEG stream for smooth zero-flicker UI display."""
    engine = request.app.state.engine

    def frame_generator():
        last_seq = -1
        while True:
            seq, jpeg_bytes = engine.wait_for_frame(last_seq, timeout=1.0)
            last_seq = seq
            if jpeg_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/video/snapshot")
def video_snapshot(request: Request) -> StreamingResponse:
    """Serve the latest annotated frame as a single JPEG image."""
    jpeg = request.app.state.engine.get_latest_jpeg()
    return StreamingResponse(io.BytesIO(jpeg), media_type="image/jpeg")


# ------------------------------------------------------------------
# Stream & Video Source Controls
# ------------------------------------------------------------------
@router.post("/stream/start")
def start_stream(payload: StreamStartRequest, request: Request) -> dict:
    engine = request.app.state.engine
    try:
        return engine.start_stream(
            source_type=payload.source_type,
            source_location=payload.source_location,
            reset_counters=payload.reset_counters,
        )
    except VideoSourceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed starting stream: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/stream/stop")
def stop_stream(request: Request) -> dict:
    return request.app.state.engine.stop_stream()


@router.get("/videos")
def list_videos() -> dict:
    """List video files available inside the local videos/ folder."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [
            {
                "name": p.name,
                "path": str(p.resolve()),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            }
            for p in VIDEOS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ],
        key=lambda x: x["name"].lower(),
    )
    return {"videos": files}


@router.post("/videos/upload")
async def upload_video(file: UploadFile = File(...)) -> dict:
    """Upload a recorded video file (.mp4, .avi, .mov, .mkv) into videos/."""
    filename = Path(file.filename or "uploaded_video.mp4").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{suffix}'. Allowed: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
        )
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    dest = VIDEOS_DIR / filename
    content = await file.read()
    dest.write_bytes(content)
    return {"name": filename, "path": str(dest.resolve()), "size_mb": round(len(content) / (1024 * 1024), 2)}


@router.get("/webcams")
def discover_webcams() -> dict:
    """Enumerate available local webcam devices."""
    return {"webcams": list_available_webcams(max_index=5)}


@router.get("/models")
def list_available_models() -> dict:
    """List local and supported YOLO model variants."""
    local_weights = sorted([p.name for p in MODELS_DIR.glob("*.pt")]) if MODELS_DIR.exists() else []
    recommended = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
    all_models = sorted(set(recommended + local_weights))
    return {"models": all_models, "downloaded": local_weights}


# ------------------------------------------------------------------
# Runtime Configuration
# ------------------------------------------------------------------
@router.get("/config")
def get_runtime_config(request: Request) -> RuntimeConfig:
    return request.app.state.engine.get_config()


@router.put("/config")
def update_runtime_config(payload: RuntimeConfig, request: Request) -> RuntimeConfig:
    try:
        return request.app.state.engine.update_config(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Historical Analytics, Overspeed Events & Vehicles (SQLite)
# ------------------------------------------------------------------
@router.get("/analytics/history")
def analytics_history(
    hours: int = Query(default=24, ge=1, le=720),
    db: Session = Depends(get_db),
) -> dict:
    repo = TrafficRepository(db)
    summary = repo.get_traffic_summary(hours=hours)
    rows = repo.get_traffic_timeseries(hours=hours)
    series = [
        {
            "id": r.id,
            "vehicle_type": r.vehicle_type,
            "direction": r.direction,
            "count": r.count,
            "timestamp": r.timestamp.isoformat(),
        }
        for r in rows
    ]
    return {"summary": summary, "events": series}


@router.get("/events/overspeed")
def list_overspeed_events(
    limit: int = Query(default=200, ge=1, le=2000),
    vehicle_type: str | None = Query(default=None),
    min_speed: float | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    repo = TrafficRepository(db)
    events = repo.list_overspeed_events(limit=limit, vehicle_type=vehicle_type, min_speed=min_speed)
    return {
        "events": [
            {
                "id": e.id,
                "tracking_id": e.tracking_id,
                "vehicle_type": e.vehicle_type,
                "estimated_speed": e.estimated_speed,
                "speed_limit": e.speed_limit,
                "calibration_mode": e.calibration_mode,
                "timestamp": e.timestamp.isoformat(),
            }
            for e in events
        ]
    }


@router.get("/events/overspeed/export")
def export_overspeed_csv(db: Session = Depends(get_db)) -> StreamingResponse:
    repo = TrafficRepository(db)
    events = repo.list_overspeed_events(limit=5000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "tracking_id", "vehicle_type", "estimated_speed_kmh", "speed_limit_kmh", "calibration_mode", "timestamp"])
    for e in events:
        writer.writerow([
            e.id,
            e.tracking_id,
            e.vehicle_type,
            e.estimated_speed,
            e.speed_limit,
            e.calibration_mode,
            e.timestamp.isoformat(),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=overspeed_events.csv"},
    )


@router.delete("/events/overspeed")
def clear_overspeed_events(db: Session = Depends(get_db)) -> dict:
    repo = TrafficRepository(db)
    deleted = repo.clear_overspeed_events()
    db.commit()
    return {"deleted": deleted}


@router.delete("/analytics/clear")
def clear_all_analytics(db: Session = Depends(get_db)) -> dict:
    repo = TrafficRepository(db)
    repo.clear_all_analytics()
    db.commit()
    return {"status": "cleared"}


@router.get("/vehicles")
def list_vehicles(
    limit: int = Query(default=200, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> dict:
    repo = TrafficRepository(db)
    vehicles = repo.list_vehicles(limit=limit)
    return {
        "vehicles": [
            {
                "id": v.id,
                "tracking_id": v.tracking_id,
                "vehicle_type": v.vehicle_type,
                "first_seen": v.first_seen.isoformat(),
                "last_seen": v.last_seen.isoformat(),
                "max_speed_kmh": v.max_speed_kmh,
                "is_overspeeding": v.is_overspeeding,
            }
            for v in vehicles
        ]
    }


# ------------------------------------------------------------------
# Saved Camera Sources CRUD
# ------------------------------------------------------------------
@router.get("/cameras")
def list_cameras(db: Session = Depends(get_db)) -> dict:
    repo = TrafficRepository(db)
    cams = repo.list_camera_sources()
    return {
        "cameras": [
            {
                "id": c.id,
                "camera_name": c.camera_name,
                "source_type": c.source_type,
                "source_url": c.source_url,
                "enabled": c.enabled,
                "created_at": c.created_at.isoformat(),
            }
            for c in cams
        ]
    }


@router.post("/cameras")
def create_camera(payload: CameraSourceCreate, db: Session = Depends(get_db)) -> dict:
    try:
        if payload.source_type != "video":
            validate_source(payload.source_type, payload.source_url)
    except VideoSourceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    repo = TrafficRepository(db)
    cam = repo.upsert_camera_source(
        camera_name=payload.camera_name,
        source_type=payload.source_type,
        source_url=payload.source_url,
        enabled=payload.enabled,
    )
    db.commit()
    return {
        "id": cam.id,
        "camera_name": cam.camera_name,
        "source_type": cam.source_type,
        "source_url": cam.source_url,
        "enabled": cam.enabled,
    }


@router.put("/cameras/{camera_id}")
def update_camera(camera_id: int, payload: CameraSourceUpdate, db: Session = Depends(get_db)) -> dict:
    repo = TrafficRepository(db)
    cam = repo.update_camera_source(
        camera_id=camera_id,
        camera_name=payload.camera_name,
        source_type=payload.source_type,
        source_url=payload.source_url,
        enabled=payload.enabled,
    )
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera source not found.")
    db.commit()
    return {
        "id": cam.id,
        "camera_name": cam.camera_name,
        "source_type": cam.source_type,
        "source_url": cam.source_url,
        "enabled": cam.enabled,
    }


@router.delete("/cameras/{camera_id}")
def delete_camera(camera_id: int, db: Session = Depends(get_db)) -> dict:
    repo = TrafficRepository(db)
    ok = repo.delete_camera_source(camera_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Camera source not found.")
    db.commit()
    return {"deleted": True}
