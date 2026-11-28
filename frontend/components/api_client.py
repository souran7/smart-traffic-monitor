"""HTTP client for communicating with the FastAPI Smart Traffic Monitor backend."""

from __future__ import annotations

import os
from typing import Any

import requests


def get_backend_base_url() -> str:
    """Return backend HTTP base URL."""
    return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def get_backend_ws_url() -> str:
    """Return backend WebSocket URL."""
    http_url = get_backend_base_url()
    if http_url.startswith("https://"):
        return "wss://" + http_url[len("https://") :]
    if http_url.startswith("http://"):
        return "ws://" + http_url[len("http://") :]
    return "ws://127.0.0.1:8000"


class BackendClient:
    """Thin resilient wrapper over FastAPI REST endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 10.0) -> None:
        self.base_url = (base_url or get_backend_base_url()).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        resp = requests.request(method, url, timeout=kwargs.pop("timeout", self.timeout), **kwargs)
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API {resp.status_code}: {detail}")
        if "application/json" in resp.headers.get("content-type", ""):
            return resp.json()
        return resp.content

    def health(self) -> dict:
        return self._request("GET", "/api/health", timeout=3.0)

    def live_stats(self) -> dict:
        return self._request("GET", "/api/stats/live", timeout=3.0)

    def start_stream(self, source_type: str, source_location: str, reset_counters: bool = True) -> dict:
        return self._request(
            "POST",
            "/api/stream/start",
            json={
                "source_type": source_type,
                "source_location": source_location,
                "reset_counters": reset_counters,
            },
            timeout=20.0,
        )

    def stop_stream(self) -> dict:
        return self._request("POST", "/api/stream/stop", timeout=10.0)

    def list_videos(self) -> list[dict]:
        return self._request("GET", "/api/videos").get("videos", [])

    def upload_video(self, filename: str, data: bytes) -> dict:
        return self._request(
            "POST",
            "/api/videos/upload",
            files={"file": (filename, data)},
            timeout=60.0,
        )

    def list_webcams(self) -> list[dict]:
        return self._request("GET", "/api/webcams", timeout=12.0).get("webcams", [])

    def list_models(self) -> dict:
        return self._request("GET", "/api/models")

    def get_config(self) -> dict:
        return self._request("GET", "/api/config")

    def update_config(self, cfg: dict) -> dict:
        return self._request("PUT", "/api/config", json=cfg, timeout=30.0)

    def get_analytics_history(self, hours: int = 24) -> dict:
        return self._request("GET", f"/api/analytics/history?hours={hours}")

    def list_overspeed_events(
        self,
        limit: int = 200,
        vehicle_type: str | None = None,
        min_speed: float | None = None,
    ) -> list[dict]:
        params: dict[str, Any] = {"limit": limit}
        if vehicle_type and vehicle_type != "all":
            params["vehicle_type"] = vehicle_type
        if min_speed is not None and min_speed > 0:
            params["min_speed"] = min_speed
        return self._request("GET", "/api/events/overspeed", params=params).get("events", [])

    def export_overspeed_csv(self) -> bytes:
        return self._request("GET", "/api/events/overspeed/export")

    def clear_overspeed_events(self) -> dict:
        return self._request("DELETE", "/api/events/overspeed")

    def clear_all_analytics(self) -> dict:
        return self._request("DELETE", "/api/analytics/clear")

    def list_vehicles(self, limit: int = 200) -> list[dict]:
        return self._request("GET", f"/api/vehicles?limit={limit}").get("vehicles", [])

    def list_cameras(self) -> list[dict]:
        return self._request("GET", "/api/cameras").get("cameras", [])

    def save_camera(self, camera_name: str, source_type: str, source_url: str, enabled: bool = True) -> dict:
        return self._request(
            "POST",
            "/api/cameras",
            json={
                "camera_name": camera_name,
                "source_type": source_type,
                "source_url": source_url,
                "enabled": enabled,
            },
        )

    def delete_camera(self, camera_id: int) -> dict:
        return self._request("DELETE", f"/api/cameras/{camera_id}")
