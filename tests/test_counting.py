"""Tests for vehicle classification mapping, counting, and line-crossing geometry."""

from __future__ import annotations

import pytest

from backend.core.detector import map_coco_class_id
from backend.core.tracker import TrackState
from backend.core.vehicle_counter import VehicleCounter, segments_intersect
from config.settings import LineConfig, Point2D


def _make_track(tid: int, vtype: str, points: list[tuple[float, float]]) -> TrackState:
    first = points[0]
    state = TrackState(
        tracking_id=tid,
        vehicle_type=vtype,
        first_seen_ts=0.0,
        last_seen_ts=0.0,
        curr_anchor=first,
    )
    for idx, (x, y) in enumerate(points[1:], start=1):
        state.record_observation((x - 10, y - 20, x + 10, y), vtype, 0.9, float(idx) * 0.1)
    return state


def test_vehicle_classification_mapping() -> None:
    assert map_coco_class_id(2) == "car"
    assert map_coco_class_id(3) == "motorcycle"
    assert map_coco_class_id(5) == "bus"
    assert map_coco_class_id(7) == "truck"
    assert map_coco_class_id(0) is None   # person
    assert map_coco_class_id(1) is None   # bicycle
    assert map_coco_class_id(99) is None


def test_segment_intersection_horizontal_and_angled() -> None:
    # Horizontal crossing
    assert segments_intersect((50, 40), (50, 60), (0, 50), (100, 50)) is True
    # Angled crossing
    assert segments_intersect((20, 80), (80, 20), (10, 10), (90, 90)) is True
    # Non-intersecting parallel
    assert segments_intersect((10, 20), (90, 20), (10, 50), (90, 50)) is False


def test_horizontal_line_crossing_incoming_and_outgoing() -> None:
    counter = VehicleCounter()
    start_line = LineConfig(start=Point2D(x=0.1, y=0.5), end=Point2D(x=0.9, y=0.5))
    exit_line = LineConfig(start=Point2D(x=0.1, y=0.8), end=Point2D(x=0.9, y=0.8))

    # Vehicle 1 moves downward (top -> bottom => incoming) across start_line at y=50
    t1 = _make_track(1, "car", [(50.0, 40.0), (50.0, 60.0)])
    events1 = counter.update([t1], 100, 100, start_line, exit_line, timestamp_sec=1.0)
    assert len(events1) == 1
    assert events1[0].direction == "incoming"
    assert events1[0].line_name == "start_line"
    assert events1[0].counted_in_total is True

    # Vehicle 2 moves upward (bottom -> top => outgoing) across exit_line at y=80
    t2 = _make_track(2, "truck", [(60.0, 90.0), (60.0, 70.0)])
    events2 = counter.update([t2], 100, 100, start_line, exit_line, timestamp_sec=2.0)
    assert len(events2) == 1
    assert events2[0].direction == "outgoing"
    assert events2[0].line_name == "exit_line"

    summary = counter.get_summary()
    assert summary["total_crossed"] == 2
    assert summary["incoming_count"] == 1
    assert summary["outgoing_count"] == 1
    assert summary["crossed_by_type"]["car"] == 1
    assert summary["crossed_by_type"]["truck"] == 1


def test_angled_line_crossing_and_duplicate_prevention() -> None:
    counter = VehicleCounter()
    start_line = LineConfig(start=Point2D(x=0.1, y=0.3), end=Point2D(x=0.9, y=0.6))
    exit_line = LineConfig(start=Point2D(x=0.1, y=0.7), end=Point2D(x=0.9, y=0.9))

    # Cross angled start line
    track = _make_track(10, "bus", [(50.0, 35.0), (50.0, 55.0)])
    ev1 = counter.update([track], 100, 100, start_line, exit_line, timestamp_sec=1.0)
    assert len(ev1) == 1
    assert ev1[0].counted_in_total is True

    # Simulate jitter back and forth across start_line in same direction -> must NOT recount
    track.record_observation((40, 20, 60, 35), "bus", 0.9, 1.1)
    track.record_observation((40, 35, 60, 55), "bus", 0.9, 1.2)
    ev2 = counter.update([track], 100, 100, start_line, exit_line, timestamp_sec=1.2)
    assert len(ev2) == 0

    # Now cross exit_line in same direction -> line_counts increments, total_crossed stays 1!
    track.record_observation((40, 65, 60, 95), "bus", 0.9, 2.0)
    ev3 = counter.update([track], 100, 100, start_line, exit_line, timestamp_sec=2.0)
    assert len(ev3) == 1
    assert ev3[0].line_name == "exit_line"
    assert ev3[0].counted_in_total is False

    summary = counter.get_summary()
    assert summary["total_crossed"] == 1
    assert summary["line_counts"]["start_line"] == 1
    assert summary["line_counts"]["exit_line"] == 1


def test_bytetrack_id_persistence_across_frames() -> None:
    import numpy as np
    import supervision as sv

    from backend.core.tracker import VehicleTracker

    tracker = VehicleTracker()
    det1 = sv.Detections(
        xyxy=np.array([[100.0, 100.0, 180.0, 160.0]], dtype=np.float32),
        confidence=np.array([0.85], dtype=np.float32),
        class_id=np.array([2], dtype=np.int32),
    )
    det2 = sv.Detections(
        xyxy=np.array([[104.0, 112.0, 184.0, 172.0]], dtype=np.float32),
        confidence=np.array([0.88], dtype=np.float32),
        class_id=np.array([2], dtype=np.int32),
    )
    t1 = tracker.update(det1, 0.0)
    t2 = tracker.update(det2, 0.033)
    assert len(t1) == 1 and len(t2) == 1
    assert t1[0].tracking_id == t2[0].tracking_id
    assert t2[0].vehicle_type == "car"

