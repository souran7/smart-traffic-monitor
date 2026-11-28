"""Tests for calibrated speed estimation and overspeed alert deduplication."""

from __future__ import annotations

import pytest

from backend.core.alert_manager import AlertManager
from backend.core.speed_estimator import SpeedEstimator
from backend.core.tracker import TrackState
from config.settings import HomographyConfig, Point2D, RuntimeConfig


def _track_with_motion(tid: int, coords: list[tuple[float, float, float]]) -> TrackState:
    x0, y0, t0 = coords[0]
    state = TrackState(
        tracking_id=tid,
        vehicle_type="car",
        first_seen_ts=t0,
        last_seen_ts=t0,
        curr_anchor=(x0, y0),
    )
    state.timed_points.append((x0, y0, t0))
    for x, y, t in coords[1:]:
        state.record_observation((x - 15, y - 30, x + 15, y), "car", 0.9, t)
    return state


def test_two_line_calibrated_speed_exact() -> None:
    estimator = SpeedEstimator()
    cfg = RuntimeConfig(
        calibration_mode="two_line",
        line_distance_meters=20.0,
        min_speed_samples=2,
    )
    track = _track_with_motion(7, [(500.0, 400.0, 0.0), (500.0, 500.0, 1.0)])
    # 20 meters in 1.0 second = 72.0 km/h
    est = estimator.estimate(
        track=track,
        frame_width=1000,
        frame_height=1000,
        config=cfg,
        cross_timestamps={"start_line": 1.0, "exit_line": 2.0},
    )
    assert est.is_calibrated is True
    assert est.source == "two_line_trap"
    assert est.speed_kmh == pytest.approx(72.0, abs=0.1)


def test_homography_calibrated_speed() -> None:
    estimator = SpeedEstimator()
    cfg = RuntimeConfig(
        calibration_mode="homography",
        min_speed_samples=2,
        homography=HomographyConfig(
            enabled=True,
            image_points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=1.0, y=0.0),
                Point2D(x=1.0, y=1.0),
                Point2D(x=0.0, y=1.0),
            ],
            road_width_meters=10.0,
            road_length_meters=40.0,
        ),
    )
    # Moving 0.5 of frame height (20m) in 1.0 second => 72 km/h
    track = _track_with_motion(
        8,
        [
            (500.0, 200.0, 0.0),
            (500.0, 450.0, 0.5),
            (500.0, 700.0, 1.0),
        ],
    )
    est = estimator.estimate(track=track, frame_width=1000, frame_height=1000, config=cfg)
    assert est.is_calibrated is True
    assert est.source == "homography"
    assert est.speed_kmh == pytest.approx(72.0, abs=0.5)


def test_uncalibrated_demo_flag() -> None:
    estimator = SpeedEstimator()
    cfg = RuntimeConfig(
        calibration_mode="uncalibrated",
        uncalibrated_px_per_meter=10.0,
        min_speed_samples=2,
    )
    track = _track_with_motion(9, [(100.0, 100.0, 0.0), (100.0, 250.0, 1.0)])
    est = estimator.estimate(track=track, frame_width=1000, frame_height=1000, config=cfg)
    assert est.is_calibrated is False
    assert est.source == "uncalibrated_demo"
    assert est.speed_kmh == pytest.approx(54.0, abs=0.2)


def test_overspeed_detection_and_cooldown_deduplication() -> None:
    manager = AlertManager()
    fast = _track_with_motion(101, [(100.0, 100.0, 0.0), (100.0, 200.0, 1.0)])
    fast.speed_kmh = 84.5

    normal = _track_with_motion(102, [(200.0, 100.0, 0.0), (200.0, 150.0, 1.0)])
    normal.speed_kmh = 48.0

    # First check at t=10.0 emits 1 alert for track 101
    alerts_1 = manager.evaluate(
        [fast, normal],
        speed_limit_kmh=60.0,
        calibration_mode="two_line",
        current_ts_sec=10.0,
        cooldown_seconds=15.0,
    )
    assert len(alerts_1) == 1
    assert alerts_1[0].tracking_id == 101
    assert fast.is_overspeeding is True
    assert normal.is_overspeeding is False

    # Check at t=12.0 within 15s cooldown -> must NOT emit duplicate alert
    alerts_2 = manager.evaluate(
        [fast, normal],
        speed_limit_kmh=60.0,
        calibration_mode="two_line",
        current_ts_sec=12.0,
        cooldown_seconds=15.0,
    )
    assert len(alerts_2) == 0

    # Check after cooldown (t=26.0) -> allowed to emit again
    alerts_3 = manager.evaluate(
        [fast, normal],
        speed_limit_kmh=60.0,
        calibration_mode="two_line",
        current_ts_sec=26.0,
        cooldown_seconds=15.0,
    )
    assert len(alerts_3) == 1
