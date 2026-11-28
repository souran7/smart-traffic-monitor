"""Unified video input abstraction supporting recorded video, webcam, and RTSP CCTV streams."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SourceType = Literal["video", "webcam", "rtsp"]


class VideoSourceError(RuntimeError):
    """Raised when a video source cannot be opened or validated."""


@dataclass(slots=True)
class FramePacket:
    """Single decoded video frame with monotonic physics timestamp."""

    frame: np.ndarray
    timestamp_sec: float
    frame_index: int
    source_fps: float


def validate_source(source_type: SourceType, source_location: str) -> str:
    """Validate source configuration before attempting OpenCV capture."""
    loc = (source_location or "").strip()
    if source_type == "video":
        if not loc:
            raise VideoSourceError("Video file path cannot be empty.")
        path = Path(loc)
        if not path.exists() or not path.is_file():
            raise VideoSourceError(f"Video file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise VideoSourceError(
                f"Unsupported video format '{path.suffix}'. Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )
        return str(path.resolve())

    if source_type == "webcam":
        try:
            idx = int(loc if loc else "0")
            if idx < 0:
                raise ValueError
        except ValueError as exc:
            raise VideoSourceError(f"Invalid webcam index '{loc}'. Must be a non-negative integer.") from exc
        return str(idx)

    if source_type == "rtsp":
        if not loc:
            raise VideoSourceError("RTSP stream URL cannot be empty.")
        parsed = urlparse(loc)
        if parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"} or not parsed.netloc:
            raise VideoSourceError(
                f"Invalid stream URL '{loc}'. Expected rtsp://, rtsps://, http://, or https:// with host."
            )
        return loc

    raise VideoSourceError(f"Unsupported source type: {source_type}")


def list_available_webcams(max_index: int = 5) -> list[dict]:
    """Probe local webcam indices safely without hanging."""
    devices: list[dict] = []
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    devices.append(
                        {
                            "index": idx,
                            "name": f"Camera {idx}" + (f" ({w}x{h})" if w and h else ""),
                            "width": w,
                            "height": h,
                        }
                    )
        finally:
            cap.release()
    return devices


class VideoSource:
    """Manages OpenCV VideoCapture lifecycle, timestamps, and RTSP reconnection."""

    def __init__(
        self,
        source_type: SourceType,
        source_location: str,
        loop_video: bool = True,
        reconnect_delay_sec: float = 3.0,
        max_reconnect_attempts: int = 0,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.source_type: SourceType = source_type
        self.source_location = validate_source(source_type, source_location)
        self.loop_video = loop_video
        self.reconnect_delay_sec = max(0.5, reconnect_delay_sec)
        self.max_reconnect_attempts = max_reconnect_attempts
        self.stop_event = stop_event

        self._cap: cv2.VideoCapture | None = None
        self.status: str = "initialized"
        self.last_error: str | None = None
        self.source_fps: float = 30.0
        self.width: int = 0
        self.height: int = 0
        self.total_frames: int = 0
        self.frame_index: int = 0
        self.reconnect_attempts: int = 0
        self._video_clock_offset: float = 0.0
        self._last_video_ts: float = 0.0

    def open(self) -> None:
        """Open the underlying OpenCV VideoCapture."""
        self.close()
        self.last_error = None
        try:
            if self.source_type == "webcam":
                idx = int(self.source_location)
                backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
                cap = cv2.VideoCapture(idx, backend)
            elif self.source_type == "rtsp":
                os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
                cap = cv2.VideoCapture(self.source_location, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
            else:
                cap = cv2.VideoCapture(self.source_location)

            if not cap.isOpened():
                cap.release()
                msg = f"Failed to open {self.source_type} source: {self.source_location}"
                self.status = "error"
                self.last_error = msg
                raise VideoSourceError(msg)

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.source_fps = fps if 1.0 <= fps <= 240.0 else 30.0
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self._cap = cap
            self.status = "connected"
            self.reconnect_attempts = 0
            logger.info(
                "Opened %s source '%s' (%dx%d @ %.1f FPS)",
                self.source_type,
                self.source_location,
                self.width,
                self.height,
                self.source_fps,
            )
        except VideoSourceError:
            raise
        except Exception as exc:
            self.status = "error"
            self.last_error = str(exc)
            raise VideoSourceError(f"Error opening {self.source_type} source: {exc}") from exc

    def _safe_cap_read(self) -> tuple[bool, np.ndarray | None]:
        """Call cap.read() while catching OpenCV C++/FFmpeg decode exceptions."""
        if self._cap is None:
            return False, None
        try:
            return self._cap.read()
        except cv2.error as exc:
            logger.warning("OpenCV read error on %s '%s': %s", self.source_type, self.source_location, exc)
            self.last_error = str(exc)
            return False, None
        except Exception as exc:
            logger.warning("Unexpected read error on %s '%s': %s", self.source_type, self.source_location, exc)
            self.last_error = str(exc)
            return False, None

    def read(self) -> FramePacket | None:
        """Read next frame, looping video files or reconnecting dropped live streams.

        Returns None if a video file finished (with loop_video=False) or a live stream
        is temporarily unavailable/reconnecting.
        """
        if self.stop_event is not None and self.stop_event.is_set():
            return None

        if self._cap is None or not self._cap.isOpened():
            if self.source_type in {"rtsp", "webcam"}:
                return self._attempt_reconnect()
            return None

        ok, frame = self._safe_cap_read()
        if ok and frame is not None and frame.size > 0:
            self.status = "connected"
            self.last_error = None
            self.reconnect_attempts = 0
            self.frame_index += 1
            if self.width == 0 or self.height == 0:
                self.height, self.width = frame.shape[:2]

            if self.source_type == "video":
                ts = self._video_clock_offset + (self.frame_index / self.source_fps)
                self._last_video_ts = ts
            else:
                ts = time.monotonic()

            return FramePacket(
                frame=frame,
                timestamp_sec=ts,
                frame_index=self.frame_index,
                source_fps=self.source_fps,
            )

        # Handle EOF on recorded video
        if self.source_type == "video":
            if self.loop_video and self._cap is not None:
                logger.info("Reached end of video '%s'; looping.", self.source_location)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._video_clock_offset = self._last_video_ts + (1.0 / self.source_fps)
                self.frame_index = 0
                ok2, frame2 = self._safe_cap_read()
                if ok2 and frame2 is not None and frame2.size > 0:
                    self.frame_index = 1
                    ts = self._video_clock_offset + (1.0 / self.source_fps)
                    self._last_video_ts = ts
                    return FramePacket(
                        frame=frame2,
                        timestamp_sec=ts,
                        frame_index=self.frame_index,
                        source_fps=self.source_fps,
                    )
            self.status = "ended"
            return None

        # Live stream dropped -> attempt reconnect
        logger.warning("Lost %s stream '%s'; attempting recovery.", self.source_type, self.source_location)
        return self._attempt_reconnect()

    def _attempt_reconnect(self) -> FramePacket | None:
        """Reconnect RTSP/webcam stream with bounded backoff."""
        if self.stop_event is not None and self.stop_event.is_set():
            return None

        if (
            self.max_reconnect_attempts > 0
            and self.reconnect_attempts >= self.max_reconnect_attempts
        ):
            self.status = "error"
            self.last_error = f"Exceeded max reconnect attempts ({self.max_reconnect_attempts})."
            return None

        self.status = "reconnecting"
        self.reconnect_attempts += 1
        delay = min(10.0, self.reconnect_delay_sec * min(self.reconnect_attempts, 4))
        logger.info(
            "Reconnecting %s (attempt %d) in %.1fs...",
            self.source_location,
            self.reconnect_attempts,
            delay,
        )
        if self.stop_event is not None:
            if self.stop_event.wait(delay):
                return None
        else:
            time.sleep(delay)

        try:
            self.open()
            if self._cap is not None and self._cap.isOpened():
                ok, frame = self._safe_cap_read()
                if ok and frame is not None and frame.size > 0:
                    self.frame_index += 1
                    return FramePacket(
                        frame=frame,
                        timestamp_sec=time.monotonic(),
                        frame_index=self.frame_index,
                        source_fps=self.source_fps,
                    )
        except VideoSourceError as exc:
            self.last_error = str(exc)
        return None

    def close(self) -> None:
        """Release capture resources."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self.status not in {"error", "ended"}:
            self.status = "disconnected"
