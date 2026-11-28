"""ByteTrack multi-object tracking and vehicle trajectory history management."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import supervision as sv
from ultralytics.trackers.byte_tracker import BYTETracker

from backend.core.detector import map_coco_class_id


class _DetectionsBoxView:
    """Lightweight NumPy adapter presenting sv.Detections in Ultralytics BYTETracker format."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    @classmethod
    def from_supervision(cls, detections: sv.Detections) -> _DetectionsBoxView:
        xyxy = np.asarray(detections.xyxy, dtype=np.float32)
        cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
        cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
        w = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0])
        h = np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
        xywh = np.stack([cx, cy, w, h], axis=1)

        conf = (
            np.asarray(detections.confidence, dtype=np.float32)
            if detections.confidence is not None
            else np.ones(len(xyxy), dtype=np.float32)
        )
        cls_ids = (
            np.asarray(detections.class_id, dtype=np.float32)
            if detections.class_id is not None
            else np.full(len(xyxy), 2.0, dtype=np.float32)
        )
        return cls(xywh=xywh, conf=conf, cls=cls_ids)

    def __len__(self) -> int:
        return len(self.xywh)

    def __getitem__(self, mask: np.ndarray) -> _DetectionsBoxView:
        return _DetectionsBoxView(
            xywh=self.xywh[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )


@dataclass(slots=True)
class TrackState:
    """Persistent state for a single tracked vehicle across frames."""

    tracking_id: int
    vehicle_type: str
    first_seen_ts: float
    last_seen_ts: float
    curr_anchor: tuple[float, float]
    prev_anchor: tuple[float, float] | None = None
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    confidence: float = 0.0
    trajectory: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=40))
    timed_points: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=60))
    class_votes: Counter = field(default_factory=Counter)
    speed_kmh: float | None = None
    is_overspeeding: bool = False

    def record_observation(
        self,
        bbox: tuple[float, float, float, float],
        vehicle_type: str,
        confidence: float,
        timestamp_sec: float,
    ) -> None:
        """Update track geometry, stabilized class label, and timed trajectory."""
        x1, y1, x2, y2 = bbox
        anchor = ((x1 + x2) / 2.0, float(y2))

        self.prev_anchor = self.curr_anchor
        self.curr_anchor = anchor
        self.bbox = bbox
        self.confidence = confidence
        self.last_seen_ts = timestamp_sec
        self.trajectory.append(anchor)
        self.timed_points.append((anchor[0], anchor[1], timestamp_sec))

        # Confidence-weighted class voting prevents flicker between car/truck/bus
        self.class_votes[vehicle_type] += max(confidence, 0.1)
        self.vehicle_type = self.class_votes.most_common(1)[0][0]


class VehicleTracker:
    """ByteTrack multi-object tracker wrapper maintaining trajectory histories."""

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 45,
        minimum_matching_threshold: float = 0.80,
        frame_rate: int = 30,
        stale_timeout_sec: float = 60.0,
    ) -> None:
        self.track_activation_threshold = track_activation_threshold
        self.lost_track_buffer = lost_track_buffer
        self.minimum_matching_threshold = minimum_matching_threshold
        self.frame_rate = max(1, int(frame_rate))
        self.stale_timeout_sec = stale_timeout_sec

        self._tracker = self._build_tracker()
        self.tracks: dict[int, TrackState] = {}

    def _build_tracker(self) -> BYTETracker:
        args = SimpleNamespace(
            track_high_thresh=max(0.15, float(self.track_activation_threshold)),
            track_low_thresh=0.1,
            new_track_thresh=max(0.20, float(self.track_activation_threshold)),
            track_buffer=int(self.lost_track_buffer),
            match_thresh=float(self.minimum_matching_threshold),
            fuse_score=True,
        )
        return BYTETracker(args)

    def reset(self, frame_rate: int | None = None) -> None:
        """Reset tracker state when switching video sources."""
        if frame_rate is not None:
            self.frame_rate = max(1, int(frame_rate))
        self._tracker = self._build_tracker()
        self.tracks.clear()

    def update_params(
        self,
        track_activation_threshold: float,
        lost_track_buffer: int,
        minimum_matching_threshold: float,
    ) -> None:
        """Update ByteTrack sensitivity parameters if changed."""
        changed = (
            abs(track_activation_threshold - self.track_activation_threshold) > 1e-6
            or lost_track_buffer != self.lost_track_buffer
            or abs(minimum_matching_threshold - self.minimum_matching_threshold) > 1e-6
        )
        if changed:
            self.track_activation_threshold = track_activation_threshold
            self.lost_track_buffer = lost_track_buffer
            self.minimum_matching_threshold = minimum_matching_threshold
            self._tracker = self._build_tracker()

    def update(self, detections: sv.Detections, timestamp_sec: float) -> list[TrackState]:
        """Update ByteTrack with frame detections and return active TrackState list."""
        if len(detections) == 0:
            self._prune_stale(timestamp_sec)
            return []

        box_view = _DetectionsBoxView.from_supervision(detections)
        tracked = self._tracker.update(box_view)
        active_states: list[TrackState] = []

        if tracked is None or len(tracked) == 0:
            self._prune_stale(timestamp_sec)
            return []

        # Output rows: [x1, y1, x2, y2, track_id, score, cls, idx]
        for row in tracked:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            conf = float(row[5])
            vtype = map_coco_class_id(int(row[6])) or "car"
            anchor = ((x1 + x2) / 2.0, y2)

            state = self.tracks.get(tid)
            if state is None:
                state = TrackState(
                    tracking_id=tid,
                    vehicle_type=vtype,
                    first_seen_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                    curr_anchor=anchor,
                )
                state.trajectory.append(anchor)
                state.timed_points.append((anchor[0], anchor[1], timestamp_sec))
                state.bbox = (x1, y1, x2, y2)
                state.confidence = conf
                state.class_votes[vtype] = max(conf, 0.1)
                self.tracks[tid] = state
            else:
                state.record_observation((x1, y1, x2, y2), vtype, conf, timestamp_sec)

            active_states.append(state)

        self._prune_stale(timestamp_sec)
        return active_states

    def _prune_stale(self, current_ts: float) -> None:
        stale_ids = [
            tid
            for tid, state in self.tracks.items()
            if (current_ts - state.last_seen_ts) > self.stale_timeout_sec
        ]
        for tid in stale_ids:
            del self.tracks[tid]
