"""FastAPI endpoint integration tests using TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


def test_api_health_config_and_camera_routes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}")
    # Clear cached settings so tmp DB URL takes effect
    from config.settings import get_settings

    get_settings.cache_clear()
    app = create_app()

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_stats = client.get("/api/stats/live")
        assert r_stats.status_code == 200
        assert "counts" in r_stats.json()

        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        cfg = r_cfg.json()
        cfg["speed_limit_kmh"] = 75.0
        r_put = client.put("/api/config", json=cfg)
        assert r_put.status_code == 200
        assert r_put.json()["speed_limit_kmh"] == 75.0

        # Invalid video path returns 400 cleanly
        r_bad = client.post(
            "/api/stream/start",
            json={"source_type": "video", "source_location": str(tmp_path / "nope.mp4")},
        )
        assert r_bad.status_code == 400

        # Camera CRUD
        r_cam = client.post(
            "/api/cameras",
            json={
                "camera_name": "South Highway",
                "source_type": "rtsp",
                "source_url": "rtsp://192.168.1.25:554/stream1",
                "enabled": True,
            },
        )
        assert r_cam.status_code == 200
        cam_id = r_cam.json()["id"]

        r_list = client.get("/api/cameras")
        assert r_list.status_code == 200
        assert any(c["id"] == cam_id for c in r_list.json()["cameras"])

        r_del = client.delete(f"/api/cameras/{cam_id}")
        assert r_del.status_code == 200

    get_settings.cache_clear()
