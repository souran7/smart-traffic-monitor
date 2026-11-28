"""Overspeed violation detection and alert cooldown/deduplication manager."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from backend.core.tracker import TrackState


@dataclass(slots=True)
class OverspeedAlert:
    """Overspeeding violation alert payload."""

    tracking_id: int
    vehicle_type: str
    estimated_speed: float
    speed_limit: float
    calibration_mode: str
    timestamp: datetime

    def to_dict(self) -> dict:
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data


class AlertManager:
    """Detects overspeeding vehicles while suppressing duplicate per-frame alerts."""

    def __init__(self, max_recent: int = 50) -> None:
        self.recent_alerts: deque[OverspeedAlert] = deque(maxlen=max_recent)
        self._last_alert_ts: dict[int, float] = {}
        self.total_alerts: int = 0

    def reset(self) -> None:
        """Clear alert cooldown history and recent buffer."""
        self.recent_alerts.clear()
        self._last_alert_ts.clear()
        self.total_alerts = 0

    def evaluate(
        self,
        tracks: list[TrackState],
        speed_limit_kmh: float,
        calibration_mode: str,
        current_ts_sec: float,
        cooldown_seconds: float = 15.0,
    ) -> list[OverspeedAlert]:
        """Check active tracks against speed limit and emit deduplicated alerts."""
        new_alerts: list[OverspeedAlert] = []

        for track in tracks:
            speed = track.speed_kmh
            if speed is None or speed <= speed_limit_kmh:
                # Preserve overspeed highlight if it previously exceeded within active session
                continue

            track.is_overspeeding = True
            last_ts = self._last_alert_ts.get(track.tracking_id)
            if last_ts is not None and (current_ts_sec - last_ts) < cooldown_seconds:
                continue

            self._last_alert_ts[track.tracking_id] = current_ts_sec
            self.total_alerts += 1
            alert = OverspeedAlert(
                tracking_id=track.tracking_id,
                vehicle_type=track.vehicle_type,
                estimated_speed=round(float(speed), 1),
                speed_limit=round(float(speed_limit_kmh), 1),
                calibration_mode=calibration_mode,
                timestamp=datetime.now(timezone.utc),
            )
            self.recent_alerts.appendleft(alert)
            new_alerts.append(alert)

        return new_alerts
