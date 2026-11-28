# Smart Traffic Monitoring System

A real-time, modular **Smart Traffic Monitoring System** powered by **YOLOv8**, **ByteTrack**, **OpenCV**, **FastAPI**, **WebSockets**, **SQLite / SQLAlchemy**, and a dark control-room **Streamlit + Plotly** dashboard.

## Features

- **Vehicle Detection & Classification**: Detects `car`, `motorcycle`, `bus`, and `truck` with confidence scores, bounding boxes, and stabilized class voting.
- **ByteTrack Multi-Object Tracking**: Assigns persistent tracking IDs, records motion trajectories, and handles short occlusions.
- **Virtual Line-Crossing Counting**: Configurable green `START LINE` and red `EXIT LINE` (horizontal or angled) plus optional ROI polygon with per-category, per-direction (`incoming` / `outgoing`), and duplicate-count prevention.
- **Calibrated Speed Estimation**:
  - **Two-Line Distance Calibration**: Measures exact travel time between `START LINE` and `EXIT LINE` over a user-configured distance in meters.
  - **4-Point Perspective Homography**: Projects ground-plane image coordinates into real-world metric coordinates `(X, Y)` in meters.
  - **Uncalibrated Demo Mode**: Clearly labeled `UNCALIBRATED DEMO` when using an approximate pixel-to-meter factor without road geometry calibration.
- **Overspeed Alert System**: Highlights speeding vehicles in red, emits deduplicated alerts with cooldown control, broadcasts via WebSocket (`/ws/live`), and persists violations to SQLite.
- **Multi-Source Video Input**:
  - Recorded video files (`.mp4`, `.avi`, `.mov`, `.mkv`)
  - Live local webcam with device discovery
  - CCTV RTSP streams with automatic reconnection recovery
- **GPU Acceleration**: Uses NVIDIA CUDA (and FP16 half precision when available) with live GPU/VRAM telemetry and automatic CPU fallback.

## Project Structure

```text
smart-traffic-monitor/
├── backend/
│   ├── main.py                  # FastAPI lifecycle & app factory
│   ├── api/                     # REST routes & WebSocket manager
│   ├── core/                    # YOLO detector, ByteTrack, counter, speed, alerts, engine
│   ├── database/                # SQLAlchemy ORM models, engine, repository
│   └── utils/                   # VideoSource, frame visualizer, GPU telemetry
├── frontend/
│   ├── app.py                   # Streamlit dashboard entrypoint
│   ├── components/              # API client & real-time MJPEG/WebSocket viewport
│   ├── pages/                   # 5 control-room pages
│   └── assets/                  # Dark control-room CSS theme
├── config/                      # Pydantic settings & persisted runtime config
├── models/                      # Downloaded YOLOv8 weights
├── videos/                      # Local/uploaded traffic videos
├── tests/                       # Unit & integration test suite
├── requirements.txt
├── .env.example
└── run.py                       # Unified single-command launcher
```

## Setup (Windows + NVIDIA CUDA)

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Check your NVIDIA driver / CUDA compatibility (`nvidia-smi`), then install a compatible CUDA build of PyTorch first (for example CUDA 12.6):
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```

3. Install the remaining project dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` if you want to customize ports, defaults, or database URL:
   ```powershell
   Copy-Item .env.example .env
   ```

## Running the Application

Start both the FastAPI backend and Streamlit control-room dashboard with one command:

```powershell
.\.venv\Scripts\python.exe run.py
```

- Dashboard UI: `http://127.0.0.1:8501`
- Backend API Docs: `http://127.0.0.1:8000/docs`
- Live MJPEG Stream: `http://127.0.0.1:8000/api/video/feed`
- Live Telemetry WebSocket: `ws://127.0.0.1:8000/ws/live`

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```
