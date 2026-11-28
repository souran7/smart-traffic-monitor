"""SQLAlchemy ORM models for traffic monitoring persistence."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.database import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Vehicle(Base):
    """Tracked vehicle lifecycle record."""

    __tablename__ = "vehicles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tracking_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    vehicle_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    max_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_overspeeding: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class TrafficCount(Base):
    """Line-crossing traffic count event record."""

    __tablename__ = "traffic_counts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vehicle_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    direction: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )

    __table_args__ = (
        Index("ix_traffic_counts_type_dir_ts", "vehicle_type", "direction", "timestamp"),
    )


class OverspeedEvent(Base):
    """Recorded overspeeding violation event."""

    __tablename__ = "overspeed_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tracking_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    vehicle_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    estimated_speed: Mapped[float] = mapped_column(Float, nullable=False)
    speed_limit: Mapped[float] = mapped_column(Float, nullable=False)
    calibration_mode: Mapped[str] = mapped_column(String(32), default="two_line", nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class CameraSource(Base):
    """Configured video, webcam, or RTSP camera source."""

    __tablename__ = "camera_sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)  # video | webcam | rtsp
    source_url: Mapped[str] = mapped_column(String(512), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
