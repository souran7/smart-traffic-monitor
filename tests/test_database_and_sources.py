"""Tests for SQLite / SQLAlchemy persistence and video source validation."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import sessionmaker

from backend.database.database import create_db_engine, init_db
from backend.database.repository import TrafficRepository
from backend.utils.video_source import VideoSourceError, validate_source


@pytest.fixture()
def db_session(tmp_path):
    db_file = tmp_path / "test_traffic.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_repository_vehicle_counts_overspeed_and_cameras(db_session) -> None:
    repo = TrafficRepository(db_session)

    # Vehicles upsert
    v1 = repo.upsert_vehicle(tracking_id=12, vehicle_type="car", speed_kmh=52.0, is_overspeeding=False)
    assert v1.tracking_id == 12
    assert v1.max_speed_kmh == 52.0

    v1_updated = repo.upsert_vehicle(tracking_id=12, vehicle_type="car", speed_kmh=78.4, is_overspeeding=True)
    assert v1_updated.id == v1.id
    assert v1_updated.max_speed_kmh == 78.4
    assert v1_updated.is_overspeeding is True

    # Traffic counts & summary
    repo.record_traffic_count("car", "incoming", 1)
    repo.record_traffic_count("bus", "outgoing", 1)
    repo.record_traffic_count("car", "incoming", 1)
    summary = repo.get_traffic_summary(hours=24)
    assert summary["total_crossings"] == 3
    assert summary["by_type"]["car"] == 2
    assert summary["by_type"]["bus"] == 1
    assert summary["by_direction"]["incoming"] == 2
    assert summary["by_direction"]["outgoing"] == 1

    # Overspeed events
    ev = repo.record_overspeed_event(
        tracking_id=12,
        vehicle_type="car",
        estimated_speed=78.4,
        speed_limit=60.0,
        calibration_mode="two_line",
    )
    assert ev.estimated_speed == 78.4
    events = repo.list_overspeed_events(vehicle_type="car", min_speed=70.0)
    assert len(events) == 1

    # Camera CRUD
    cam = repo.upsert_camera_source("North Gate", "rtsp", "rtsp://127.0.0.1:554/live", enabled=True)
    assert cam.camera_name == "North Gate"
    repo.update_camera_source(cam.id, enabled=False)
    assert repo.get_camera_source(cam.id).enabled is False
    assert len(repo.list_camera_sources()) == 1
    assert repo.delete_camera_source(cam.id) is True
    assert len(repo.list_camera_sources()) == 0


def test_video_source_validation(tmp_path) -> None:
    with pytest.raises(VideoSourceError):
        validate_source("video", str(tmp_path / "missing.mp4"))

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(VideoSourceError):
        validate_source("video", str(bad_ext))

    good_vid = tmp_path / "traffic.mp4"
    good_vid.write_bytes(b"00")
    assert validate_source("video", str(good_vid)).endswith("traffic.mp4")

    assert validate_source("webcam", "0") == "0"
    with pytest.raises(VideoSourceError):
        validate_source("webcam", "-1")

    assert validate_source("rtsp", "rtsp://user:pass@192.168.1.10:554/h264")
    with pytest.raises(VideoSourceError):
        validate_source("rtsp", "not-a-valid-url")


def test_rtsp_cv2_error_triggers_clean_recovery() -> None:
    import cv2
    import numpy as np

    from backend.utils.video_source import VideoSource

    src = VideoSource("rtsp", "rtsp://127.0.0.1:554/live", reconnect_delay_sec=0.5, max_reconnect_attempts=1)

    class _FlakyCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            raise cv2.error("simulated ffmpeg decode exception")

        def release(self) -> None:
            pass

    good_frame = np.zeros((16, 16, 3), dtype=np.uint8)

    class _GoodCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, good_frame

        def release(self) -> None:
            pass

    src._cap = _FlakyCap()
    src.open = lambda: setattr(src, "_cap", _GoodCap())  # type: ignore[method-assign]

    pkt = src.read()
    assert pkt is not None
    assert pkt.frame.shape == (16, 16, 3)
