"""Configurable virtual line-crossing vehicle counter with duplicate prevention."""

from __future__ import annotations

from dataclasses import dataclass

from backend.core.tracker import TrackState
from config.settings import LineConfig

VEHICLE_CATEGORIES = ("car", "motorcycle", "bus", "truck")


@dataclass(slots=True)
class CrossingEvent:
    """Represents a single verified line-crossing event."""

    tracking_id: int
    vehicle_type: str
    line_name: str      # "start_line" | "exit_line"
    direction: str      # "incoming" | "outgoing"
    timestamp_sec: float
    counted_in_total: bool


def _orientation(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    """2D cross product (b - a) x (c - a)."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> bool:
    """Check if collinear point c lies on segment ab."""
    return (
        min(a[0], b[0]) - 1e-6 <= c[0] <= max(a[0], b[0]) + 1e-6
        and min(a[1], b[1]) - 1e-6 <= c[1] <= max(a[1], b[1]) + 1e-6
    )


def segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if segment p1->p2 intersects segment q1->q2 (supports angled lines)."""
    o1 = _orientation(p1, p2, q1)
    o2 = _orientation(p1, p2, q2)
    o3 = _orientation(q1, q2, p1)
    o4 = _orientation(q1, q2, p2)

    eps = 1e-6
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True

    if abs(o1) <= eps and _on_segment(p1, p2, q1):
        return True
    if abs(o2) <= eps and _on_segment(p1, p2, q2):
        return True
    if abs(o3) <= eps and _on_segment(q1, q2, p1):
        return True
    if abs(o4) <= eps and _on_segment(q1, q2, p2):
        return True
    return False


def classify_crossing_direction(
    line_start: tuple[float, float],
    line_end: tuple[float, float],
    prev_pt: tuple[float, float],
    curr_pt: tuple[float, float],
) -> str | None:
    """Determine crossing direction ('incoming' or 'outgoing') relative to directed line.

    For a horizontal left-to-right line in image coords (y increases downward):
    - Moving top-to-bottom (approaching camera): orientation(line_start, line_end, prev) < 0 -> > 0 => 'incoming'
    - Moving bottom-to-top (moving away): orientation > 0 -> < 0 => 'outgoing'
    """
    side_prev = _orientation(line_start, line_end, prev_pt)
    side_curr = _orientation(line_start, line_end, curr_pt)
    if side_prev <= 0 and side_curr > 0:
        return "incoming"
    if side_prev >= 0 and side_curr < 0:
        return "outgoing"
    # Fallback using vertical motion if grazing exact endpoint
    if curr_pt[1] > prev_pt[1]:
        return "incoming"
    if curr_pt[1] < prev_pt[1]:
        return "outgoing"
    return None


class VehicleCounter:
    """Counts unique tracked vehicles crossing configurable START and EXIT lines."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all counters and deduplication history."""
        self.counts_by_type: dict[str, int] = {k: 0 for k in VEHICLE_CATEGORIES}
        self.counts_by_direction: dict[str, int] = {"incoming": 0, "outgoing": 0}
        self.line_counts: dict[str, int] = {"start_line": 0, "exit_line": 0}
        self.total_crossed: int = 0
        self.seen_vehicle_ids: dict[int, str] = {}

        # Deduplication sets:
        # 1) (tracking_id, line_name, direction) prevents re-counting jitter on same line
        # 2) (tracking_id, direction) prevents counting same vehicle twice across start+exit lines
        self._crossed_line_dir: set[tuple[int, str, str]] = set()
        self._counted_dir: set[tuple[int, str]] = set()
        self.line_cross_timestamps: dict[int, dict[str, float]] = {}

    def update(
        self,
        tracks: list[TrackState],
        frame_width: int,
        frame_height: int,
        start_line: LineConfig,
        exit_line: LineConfig,
        timestamp_sec: float,
    ) -> list[CrossingEvent]:
        """Inspect active tracks for line crossings and return newly emitted events."""
        events: list[CrossingEvent] = []

        lines_px = {
            "start_line": (
                (start_line.start.x * frame_width, start_line.start.y * frame_height),
                (start_line.end.x * frame_width, start_line.end.y * frame_height),
            ),
            "exit_line": (
                (exit_line.start.x * frame_width, exit_line.start.y * frame_height),
                (exit_line.end.x * frame_width, exit_line.end.y * frame_height),
            ),
        }

        for track in tracks:
            self.seen_vehicle_ids[track.tracking_id] = track.vehicle_type
            if track.prev_anchor is None:
                continue

            prev_pt = track.prev_anchor
            curr_pt = track.curr_anchor
            # Ignore micro-jitter (< 1.5 px movement)
            if (curr_pt[0] - prev_pt[0]) ** 2 + (curr_pt[1] - prev_pt[1]) ** 2 < 2.25:
                continue

            for line_name, (lp1, lp2) in lines_px.items():
                if not segments_intersect(prev_pt, curr_pt, lp1, lp2):
                    continue

                direction = classify_crossing_direction(lp1, lp2, prev_pt, curr_pt)
                if direction is None:
                    continue

                line_key = (track.tracking_id, line_name, direction)
                if line_key in self._crossed_line_dir:
                    continue

                self._crossed_line_dir.add(line_key)
                self.line_counts[line_name] = self.line_counts.get(line_name, 0) + 1
                self.line_cross_timestamps.setdefault(track.tracking_id, {})[line_name] = timestamp_sec

                dir_key = (track.tracking_id, direction)
                counted_in_total = False
                if dir_key not in self._counted_dir:
                    self._counted_dir.add(dir_key)
                    vtype = track.vehicle_type if track.vehicle_type in self.counts_by_type else "car"
                    self.counts_by_type[vtype] = self.counts_by_type.get(vtype, 0) + 1
                    self.counts_by_direction[direction] = self.counts_by_direction.get(direction, 0) + 1
                    self.total_crossed += 1
                    counted_in_total = True

                events.append(
                    CrossingEvent(
                        tracking_id=track.tracking_id,
                        vehicle_type=track.vehicle_type,
                        line_name=line_name,
                        direction=direction,
                        timestamp_sec=timestamp_sec,
                        counted_in_total=counted_in_total,
                    )
                )

        return events

    def get_summary(self) -> dict:
        """Return snapshot of live counting statistics."""
        unique_by_type = {k: 0 for k in VEHICLE_CATEGORIES}
        for vtype in self.seen_vehicle_ids.values():
            key = vtype if vtype in unique_by_type else "car"
            unique_by_type[key] += 1

        return {
            "total_unique_vehicles": len(self.seen_vehicle_ids),
            "unique_by_type": unique_by_type,
            "total_crossed": self.total_crossed,
            "crossed_by_type": dict(self.counts_by_type),
            "incoming_count": self.counts_by_direction.get("incoming", 0),
            "outgoing_count": self.counts_by_direction.get("outgoing", 0),
            "line_counts": dict(self.line_counts),
        }
