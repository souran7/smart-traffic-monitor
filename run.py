"""Unified launcher for Smart Traffic Monitor (FastAPI backend + Streamlit dashboard)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings


def _wait_for_backend(url: str, timeout_sec: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    settings = get_settings()
    backend_url = f"http://{settings.backend_host}:{settings.backend_port}"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["BACKEND_URL"] = backend_url

    print(f"[SMART TRAFFIC MONITOR] Starting FastAPI backend at {backend_url} ...")
    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            settings.backend_host,
            "--port",
            str(settings.backend_port),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    if not _wait_for_backend(backend_url, timeout_sec=40.0):
        print("[ERROR] FastAPI backend failed to respond on /api/health.")
        backend_proc.terminate()
        return 1

    print(
        f"[SMART TRAFFIC MONITOR] Starting Streamlit dashboard at "
        f"http://{settings.backend_host}:{settings.frontend_port} ..."
    )
    frontend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "frontend" / "app.py"),
            "--server.address",
            settings.backend_host,
            "--server.port",
            str(settings.frontend_port),
            "--server.headless",
            "false",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    def _shutdown(*_args) -> None:
        print("\n[SMART TRAFFIC MONITOR] Shutting down services...")
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend_proc, backend_proc):
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        while backend_proc.poll() is None and frontend_proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
