"""Repository layer encapsulating all SQLite CRUD and analytics queries."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.database.models import CameraSource, OverspeedEvent, TrafficCount, Vehicle


class TrafficRepository:
    """Data access methods for vehicles, counts, overspeed events, and cameras."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Vehicles
    # ------------------------------------------------------------------
    def upsert_vehicle(
        self,
        tracking_id: int,
        vehicle_type: str,
        seen_at: datetime | None = None,
        speed_kmh: float | None = None,
        is_overspeeding: bool = False,
    ) -> Vehicle:
        """Create or update a tracked vehicle record."""
        now = seen_at or datetime.now(timezone.utc)
        stmt = (
            select(Vehicle)
            .where(Vehicle.tracking_id == tracking_id)
            .order_by(Vehicle.id.desc())
            .limit(1)
        )
        vehicle = self.session.scalar(stmt)
        if vehicle is None:
            vehicle = Vehicle(
                tracking_id=tracking_id,
                vehicle_type=vehicle_type,
                first_seen=now,
                last_seen=now,
                max_speed_kmh=speed_kmh,
                is_overspeeding=is_overspeeding,
            )
            self.session.add(vehicle)
        else:
            vehicle.vehicle_type = vehicle_type
            vehicle.last_seen = now
            if speed_kmh is not None:
                if vehicle.max_speed_kmh is None or speed_kmh > vehicle.max_speed_kmh:
                    vehicle.max_speed_kmh = speed_kmh
            if is_overspeeding:
                vehicle.is_overspeeding = True
        self.session.flush()
        return vehicle

    def list_vehicles(self, limit: int = 200) -> list[Vehicle]:
        """Return most recently seen vehicles."""
        stmt = select(Vehicle).order_by(Vehicle.last_seen.desc()).limit(limit)
        return list(self.session.scalars(stmt).all())

    # ------------------------------------------------------------------
    # Traffic Counts
    # ------------------------------------------------------------------
    def record_traffic_count(
        self,
        vehicle_type: str,
        direction: str,
        count: int = 1,
        timestamp: datetime | None = None,
    ) -> TrafficCount:
        """Persist a line-crossing count event."""
        entry = TrafficCount(
            vehicle_type=vehicle_type,
            direction=direction,
            count=count,
            timestamp=timestamp or datetime.now(timezone.utc),
        )
        self.session.add(entry)
        self.session.flush()
        return entry

    def get_traffic_summary(self, hours: int = 24) -> dict:
        """Return aggregated counts by vehicle_type and direction over the lookback window."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        rows = self.session.execute(
            select(
                TrafficCount.vehicle_type,
                TrafficCount.direction,
                func.coalesce(func.sum(TrafficCount.count), 0),
            )
            .where(TrafficCount.timestamp >= cutoff)
            .group_by(TrafficCount.vehicle_type, TrafficCount.direction)
        ).all()

        by_type: dict[str, int] = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        by_direction: dict[str, int] = {"incoming": 0, "outgoing": 0}
        total = 0
        for vtype, direction, cnt in rows:
            cnt_int = int(cnt or 0)
            by_type[vtype] = by_type.get(vtype, 0) + cnt_int
            by_direction[direction] = by_direction.get(direction, 0) + cnt_int
            total += cnt_int

        return {
            "total_crossings": total,
            "by_type": by_type,
            "by_direction": by_direction,
            "window_hours": hours,
        }

    def get_traffic_timeseries(self, hours: int = 24, limit: int = 2000) -> list[TrafficCount]:
        """Return raw traffic count events within the lookback window for Plotly charts."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        stmt = (
            select(TrafficCount)
            .where(TrafficCount.timestamp >= cutoff)
            .order_by(TrafficCount.timestamp.asc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    # ------------------------------------------------------------------
    # Overspeed Events
    # ------------------------------------------------------------------
    def record_overspeed_event(
        self,
        tracking_id: int,
        vehicle_type: str,
        estimated_speed: float,
        speed_limit: float,
        calibration_mode: str = "two_line",
        timestamp: datetime | None = None,
    ) -> OverspeedEvent:
        """Persist an overspeed violation event."""
        event_row = OverspeedEvent(
            tracking_id=tracking_id,
            vehicle_type=vehicle_type,
            estimated_speed=round(float(estimated_speed), 2),
            speed_limit=round(float(speed_limit), 2),
            calibration_mode=calibration_mode,
            timestamp=timestamp or datetime.now(timezone.utc),
        )
        self.session.add(event_row)
        self.session.flush()
        return event_row

    def list_overspeed_events(
        self,
        limit: int = 100,
        vehicle_type: str | None = None,
        min_speed: float | None = None,
    ) -> list[OverspeedEvent]:
        """Return recent overspeed events with optional filtering."""
        stmt = select(OverspeedEvent)
        if vehicle_type and vehicle_type != "all":
            stmt = stmt.where(OverspeedEvent.vehicle_type == vehicle_type)
        if min_speed is not None:
            stmt = stmt.where(OverspeedEvent.estimated_speed >= min_speed)
        stmt = stmt.order_by(OverspeedEvent.timestamp.desc()).limit(limit)
        return list(self.session.scalars(stmt).all())

    def clear_overspeed_events(self) -> int:
        """Delete all overspeed events and return deleted count."""
        res = self.session.execute(delete(OverspeedEvent))
        self.session.flush()
        return int(res.rowcount or 0)

    def clear_all_analytics(self) -> None:
        """Delete historical vehicle, traffic count, and overspeed rows."""
        self.session.execute(delete(OverspeedEvent))
        self.session.execute(delete(TrafficCount))
        self.session.execute(delete(Vehicle))
        self.session.flush()

    # ------------------------------------------------------------------
    # Camera Sources
    # ------------------------------------------------------------------
    def list_camera_sources(self) -> list[CameraSource]:
        """Return all configured camera sources."""
        stmt = select(CameraSource).order_by(CameraSource.id.asc())
        return list(self.session.scalars(stmt).all())

    def get_camera_source(self, camera_id: int) -> CameraSource | None:
        """Return a single camera source by ID."""
        return self.session.get(CameraSource, camera_id)

    def upsert_camera_source(
        self,
        camera_name: str,
        source_type: str,
        source_url: str,
        enabled: bool = True,
    ) -> CameraSource:
        """Create or update a camera source by unique name."""
        existing = self.session.scalar(
            select(CameraSource).where(CameraSource.camera_name == camera_name)
        )
        if existing is None:
            existing = CameraSource(
                camera_name=camera_name,
                source_type=source_type,
                source_url=source_url,
                enabled=enabled,
            )
            self.session.add(existing)
        else:
            existing.source_type = source_type
            existing.source_url = source_url
            existing.enabled = enabled
        self.session.flush()
        return existing

    def update_camera_source(
        self,
        camera_id: int,
        camera_name: str | None = None,
        source_type: str | None = None,
        source_url: str | None = None,
        enabled: bool | None = None,
    ) -> CameraSource | None:
        """Update an existing camera source by ID."""
        cam = self.session.get(CameraSource, camera_id)
        if cam is None:
            return None
        if camera_name is not None:
            cam.camera_name = camera_name
        if source_type is not None:
            cam.source_type = source_type
        if source_url is not None:
            cam.source_url = source_url
        if enabled is not None:
            cam.enabled = enabled
        self.session.flush()
        return cam

    def delete_camera_source(self, camera_id: int) -> bool:
        """Delete a camera source by ID."""
        cam = self.session.get(CameraSource, camera_id)
        if cam is None:
            return False
        self.session.delete(cam)
        self.session.flush()
        return True
