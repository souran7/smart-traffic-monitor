"""Application settings and runtime configuration management."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
VIDEOS_DIR = BASE_DIR / "videos"
LOGS_DIR = BASE_DIR / "logs"
RUNTIME_CONFIG_PATH = BASE_DIR / "config" / "runtime_config.json"

for _directory in (MODELS_DIR, VIDEOS_DIR, LOGS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


class Point2D(BaseModel):
    """Normalized 2D coordinate in [0.0, 1.0] relative to frame dimensions."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class LineConfig(BaseModel):
    """Two-point counting/calibration line in normalized coordinates."""

    start: Point2D
    end: Point2D


class HomographyConfig(BaseModel):
    """4-point road perspective calibration mapping image points to meters."""

    enabled: bool = False
    image_points: list[Point2D] = Field(
        default_factory=lambda: [
            Point2D(x=0.30, y=0.48),
            Point2D(x=0.70, y=0.48),
            Point2D(x=0.92, y=0.88),
            Point2D(x=0.08, y=0.88),
        ],
        min_length=4,
        max_length=4,
    )
    road_width_meters: float = Field(default=10.0, gt=0.5, le=200.0)
    road_length_meters: float = Field(default=30.0, gt=0.5, le=500.0)


class RuntimeConfig(BaseModel):
    """Mutable runtime parameters configurable from API and Dashboard."""

    # Model & Inference
    yolo_model: str = "yolov8n.pt"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    use_half: bool = True
    imgsz: int = Field(default=640, ge=320, le=1280)
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.10, le=0.95)
    frame_skip: int = Field(default=0, ge=0, le=5)

    # ByteTrack
    track_activation_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    lost_track_buffer: int = Field(default=45, ge=5, le=300)
    minimum_matching_threshold: float = Field(default=0.80, ge=0.10, le=0.99)

    # Counting lines (normalized 0..1)
    start_line: LineConfig = Field(
        default_factory=lambda: LineConfig(
            start=Point2D(x=0.10, y=0.55),
            end=Point2D(x=0.90, y=0.55),
        )
    )
    exit_line: LineConfig = Field(
        default_factory=lambda: LineConfig(
            start=Point2D(x=0.05, y=0.78),
            end=Point2D(x=0.95, y=0.78),
        )
    )
    roi_enabled: bool = False
    roi_polygon: list[Point2D] = Field(
        default_factory=lambda: [
            Point2D(x=0.05, y=0.30),
            Point2D(x=0.95, y=0.30),
            Point2D(x=0.98, y=0.95),
            Point2D(x=0.02, y=0.95),
        ]
    )

    # Speed Estimation & Alerts
    speed_limit_kmh: float = Field(default=60.0, ge=5.0, le=250.0)
    calibration_mode: Literal["two_line", "homography", "uncalibrated"] = "two_line"
    line_distance_meters: float = Field(default=15.0, gt=0.5, le=500.0)
    uncalibrated_px_per_meter: float = Field(default=14.0, gt=0.5, le=200.0)
    homography: HomographyConfig = Field(default_factory=HomographyConfig)
    alert_cooldown_seconds: float = Field(default=15.0, ge=1.0, le=300.0)
    min_speed_samples: int = Field(default=4, ge=1, le=30)

    # Visualization
    show_trajectories: bool = True
    show_roi: bool = False
    show_hud: bool = True
    loop_video: bool = True

    def save(self, path: Path = RUNTIME_CONFIG_PATH) -> None:
        """Persist runtime config atomically to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load_or_default(
        cls,
        settings: Settings | None = None,
        path: Path = RUNTIME_CONFIG_PATH,
    ) -> RuntimeConfig:
        """Load persisted runtime config or build defaults from Settings."""
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return cls.model_validate(raw)
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "Failed to parse runtime_config.json (%s); using defaults.", exc
                )
        if settings is not None:
            return cls(
                yolo_model=settings.yolo_model,
                device=settings.device,
                use_half=settings.use_half,
                imgsz=settings.imgsz,
                confidence_threshold=settings.confidence_threshold,
                iou_threshold=settings.iou_threshold,
                track_activation_threshold=settings.track_activation_threshold,
                lost_track_buffer=settings.lost_track_buffer,
                minimum_matching_threshold=settings.minimum_matching_threshold,
                speed_limit_kmh=settings.speed_limit_kmh,
                calibration_mode=settings.calibration_mode,
                line_distance_meters=settings.line_distance_meters,
                uncalibrated_px_per_meter=settings.uncalibrated_px_per_meter,
                alert_cooldown_seconds=settings.alert_cooldown_seconds,
            )
        return cls()


class Settings(BaseSettings):
    """Static environment settings loaded from .env and environment variables."""

    app_name: str = "SMART TRAFFIC MONITOR"
    environment: str = "production"
    log_level: str = "INFO"

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    frontend_port: int = 8501

    database_url: str = f"sqlite:///{(BASE_DIR / 'traffic_monitor.db').as_posix()}"

    yolo_model: str = "yolov8n.pt"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    use_half: bool = True
    imgsz: int = 640
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45

    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 45
    minimum_matching_threshold: float = 0.80

    speed_limit_kmh: float = 60.0
    calibration_mode: Literal["two_line", "homography", "uncalibrated"] = "two_line"
    line_distance_meters: float = 15.0
    uncalibrated_px_per_meter: float = 14.0
    alert_cooldown_seconds: float = 15.0

    rtsp_reconnect_delay_sec: float = 3.0
    rtsp_max_reconnect_attempts: int = 0
    target_stream_fps: int = 30
    jpeg_quality: int = 82

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()


def configure_logging(level: str = "INFO") -> None:
    """Configure structured root logging for console and rotating file output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        from logging.handlers import RotatingFileHandler

        handlers.append(
            RotatingFileHandler(
                LOGS_DIR / "traffic_monitor.log",
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
        )
    except OSError:
        pass

    logging.basicConfig(
        level=numeric_level,
        format=log_format,
        handlers=handlers,
        force=True,
    )
