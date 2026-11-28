"""Real-time traffic monitoring engine orchestrating CV, tracking, analytics, and DB persistence."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from backend.core.alert_manager import AlertManager
from backend.core.detector import ModelLoadError, VehicleDetector
from backend.core.speed_estimator import SpeedEstimator
from backend.core.tracker import TrackState, VehicleTracker
from backend.core.vehicle_counter import VEHICLE_CATEGORIES, VehicleCounter
from backend.database.database import SessionLocal, session_scope
from backend.database.repository import TrafficRepository
from backend.utils.gpu_utils import get_gpu_telemetry
from backend.utils.video_source import SourceType, VideoSource, VideoSourceError
from backend.utils.visualizer import render_annotated_frame
from config.settings import RuntimeConfig, Settings, get_settings

logger = logging.getLogger(__name__)


def build_standby_frame(title: str, subtitle: str, status_color: tuple[int, int, int] = (0, 230, 118)) -> np.ndarray:
    """Create a dark control-room standby frame when no video stream is active."""
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    frame[:] = (16, 20, 26)
    # Subtle technical grid
    for x in range(0, 960, 48):
        cv2.line(frame, (x, 0), (x, 540), (24, 30, 38), 1)
    for y in range(0, 540, 48):
        cv2.line(frame, (0, y), (960, y), (24, 30, 38), 1)

    cv2.rectangle(frame, (24, 24), (936, 516), (44, 54, 68), 1)
    cv2.circle(frame, (480, 210), 26, status_color, 2, cv2.LINE_AA)
    cv2.circle(frame, (480, 210), 8, status_color, -1, cv2.LINE_AA)

    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(
        frame,
        title,
        ((960 - tw) // 2, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (235, 240, 248),
        2,
        cv2.LINE_AA,
    )
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(
        frame,
        subtitle,
        ((960 - sw) // 2, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (150, 165, 182),
        1,
        cv2.LINE_AA,
    )
    return frame


class TrafficMonitorEngine:
    """Thread-safe background engine driving inference, analytics, MJPEG stream, and telemetry."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.config = RuntimeConfig.load_or_default(self.settings)

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self.detector: VehicleDetector | None = None
        self.detector_error: str | None = None
        self.tracker = VehicleTracker(
            track_activation_threshold=self.config.track_activation_threshold,
            lost_track_buffer=self.config.lost_track_buffer,
            minimum_matching_threshold=self.config.minimum_matching_threshold,
        )
        self.counter = VehicleCounter()
        self.speed_estimator = SpeedEstimator()
        self.alert_manager = AlertManager()

        self._video_source: VideoSource | None = None
        self.source_type: SourceType | None = None
        self.source_location: str = ""
        self.processing_status: str = "idle"
        self.camera_status: str = "disconnected"
        self.last_error: str | None = None

        self._latest_jpeg: bytes = self._encode_jpeg(
            build_standby_frame("SMART TRAFFIC MONITOR", "Select a Video, Webcam, or RTSP source to begin")
        )
        self._frame_seq: int = 0
        self._processed_frames: int = 0
        self._fps: float = 0.0
        self._inference_ms: float = 0.0
        self._total_latency_ms: float = 0.0

        self._telemetry_history: deque[dict] = deque(maxlen=90)
        self._last_gpu_poll: float = 0.0
        self._cached_gpu: dict = get_gpu_telemetry(self.config.device).to_dict()
        self._last_db_vehicle_sync: float = 0.0
        self._pending_vehicle_updates: dict[int, TrackState] = {}
        self._on_stats_callback: Callable[[dict], None] | None = None

    def initialize_detector(self) -> None:
        """Load the YOLO model eagerly at startup (safe if weights download needed)."""
        with self._lock:
            if self.detector is not None:
                return
            try:
                self.detector = VehicleDetector(
                    model_name=self.config.yolo_model,
                    device=self.config.device,
                    use_half=self.config.use_half,
                    imgsz=self.config.imgsz,
                    confidence_threshold=self.config.confidence_threshold,
                    iou_threshold=self.config.iou_threshold,
                )
                self.detector_error = None
                self._cached_gpu = get_gpu_telemetry(self.detector.active_device).to_dict()
            except ModelLoadError as exc:
                self.detector_error = str(exc)
                self.last_error = str(exc)
                logger.error("Detector initialization failed: %s", exc)

    def set_stats_callback(self, callback: Callable[[dict], None] | None) -> None:
        """Register optional callback notified whenever a new stats snapshot is ready."""
        self._on_stats_callback = callback

    def _encode_jpeg(self, frame: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.settings.jpeg_quality)],
        )
        return buf.tobytes() if ok else b""

    def _publish_frame(self, frame: np.ndarray) -> None:
        jpeg = self._encode_jpeg(frame)
        if not jpeg:
            return
        with self._frame_cond:
            self._latest_jpeg = jpeg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        """Block briefly until a newer JPEG frame is available for MJPEG streaming."""
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def get_config(self) -> RuntimeConfig:
        with self._lock:
            return self.config.model_copy(deep=True)

    def update_config(self, new_config: RuntimeConfig) -> RuntimeConfig:
        """Apply updated runtime configuration and persist to disk."""
        with self._lock:
            self.config = new_config.model_copy(deep=True)
            self.config.save()

            self.tracker.update_params(
                track_activation_threshold=self.config.track_activation_threshold,
                lost_track_buffer=self.config.lost_track_buffer,
                minimum_matching_threshold=self.config.minimum_matching_threshold,
            )

            if self.detector is not None:
                try:
                    self.detector.reload_config(
                        model_name=self.config.yolo_model,
                        device=self.config.device,
                        use_half=self.config.use_half,
                        imgsz=self.config.imgsz,
                        confidence_threshold=self.config.confidence_threshold,
                        iou_threshold=self.config.iou_threshold,
                    )
                    self.detector_error = None
                except ModelLoadError as exc:
                    self.detector_error = str(exc)
                    self.last_error = str(exc)

            if self._video_source is not None and self._video_source.source_type == "video":
                self._video_source.loop_video = self.config.loop_video

            return self.config.model_copy(deep=True)

    def start_stream(
        self,
        source_type: SourceType,
        source_location: str,
        reset_counters: bool = True,
    ) -> dict:
        """Start or switch the active video processing stream."""
        self.stop_stream()
        self.initialize_detector()
        if self.detector is None:
            raise RuntimeError(self.detector_error or "YOLO detector failed to initialize.")

        self._stop_event.clear()
        source = VideoSource(
            source_type=source_type,
            source_location=source_location,
            loop_video=self.config.loop_video,
            reconnect_delay_sec=self.settings.rtsp_reconnect_delay_sec,
            max_reconnect_attempts=self.settings.rtsp_max_reconnect_attempts,
            stop_event=self._stop_event,
        )
        source.open()

        with self._lock:
            if reset_counters:
                self.counter.reset()
                self.speed_estimator.reset()
                self.alert_manager.reset()
                self._telemetry_history.clear()
                self._processed_frames = 0

            self.tracker.reset(frame_rate=int(round(source.source_fps)))
            self._video_source = source
            self.source_type = source_type
            self.source_location = source.source_location
            self.processing_status = "running"
            self.camera_status = source.status
            self.last_error = None
            self._stop_event.clear()

            self._worker = threading.Thread(
                target=self._run_loop,
                name="TrafficMonitorWorker",
                daemon=True,
            )
            self._worker.start()

        return self.get_live_stats()

    def stop_stream(self) -> dict:
        """Stop active processing thread and release capture cleanly."""
        self._stop_event.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=5.0)

        self._flush_pending_vehicles(force=True)

        with self._lock:
            if self._video_source is not None:
                self._video_source.close()
                self._video_source = None
            self._worker = None
            self.processing_status = "stopped"
            self.camera_status = "disconnected"
            self._fps = 0.0
            self._publish_frame(
                build_standby_frame(
                    "STREAM STOPPED",
                    "Ready — select a source in Live Monitoring or Camera Configuration",
                    status_color=(0, 184, 255),
                )
            )
        return self.get_live_stats()

    def _run_loop(self) -> None:
        """Main background frame-processing loop."""
        logger.info("Traffic monitor worker loop started (%s: %s)", self.source_type, self.source_location)
        fps_ema = 0.0
        frame_counter = 0
        last_ui_push = 0.0

        while not self._stop_event.is_set():
            src = self._video_source
            if src is None:
                break

            loop_t0 = time.perf_counter()
            packet = src.read()

            if packet is None:
                with self._lock:
                    self.camera_status = src.status
                    self.last_error = src.last_error
                    if src.status == "ended":
                        self.processing_status = "stopped"
                        self._publish_frame(
                            build_standby_frame("VIDEO COMPLETE", "Playback finished (looping disabled)")
                        )
                        break
                    elif src.status == "reconnecting":
                        self.processing_status = "reconnecting"
                        self._publish_frame(
                            build_standby_frame(
                                "RECONNECTING STREAM...",
                                f"Attempt #{src.reconnect_attempts} to {self.source_location}",
                                status_color=(0, 184, 255),
                            )
                        )
                    elif src.status == "error":
                        self.processing_status = "error"
                        self._publish_frame(
                            build_standby_frame(
                                "STREAM ERROR",
                                src.last_error or "Unable to read frames from source",
                                status_color=(48, 59, 255),
                            )
                        )
                        break
                time.sleep(0.1)
                continue

            frame_counter += 1
            cfg = self.get_config()
            if cfg.frame_skip > 0 and (frame_counter % (cfg.frame_skip + 1)) != 1:
                continue

            try:
                annotated, snapshot = self.process_single_frame(
                    packet.frame,
                    packet.timestamp_sec,
                    cfg=cfg,
                    loop_start=loop_t0,
                    fps_ema=fps_ema,
                )
                elapsed = max(1e-4, time.perf_counter() - loop_t0)
                inst_fps = 1.0 / elapsed
                fps_ema = inst_fps if fps_ema == 0.0 else (0.2 * inst_fps + 0.8 * fps_ema)

                with self._lock:
                    self._fps = round(fps_ema, 1)
                    self.camera_status = src.status
                    self.processing_status = "running"
                    self.last_error = None
                self._publish_frame(annotated)

                # Pace recorded video roughly to source FPS so real-time viewing feels natural
                if src.source_type == "video":
                    target_dt = 1.0 / max(1.0, min(src.source_fps, float(self.settings.target_stream_fps)))
                    remaining = target_dt - (time.perf_counter() - loop_t0)
                    if remaining > 0.002:
                        time.sleep(min(remaining, 0.05))

                now = time.monotonic()
                if self._on_stats_callback and (now - last_ui_push) >= 0.25:
                    last_ui_push = now
                    self._on_stats_callback(snapshot)

            except Exception as exc:
                logger.exception("Frame processing error: %s", exc)
                with self._lock:
                    self.last_error = str(exc)
                time.sleep(0.1)

        self._flush_pending_vehicles(force=True)
        logger.info("Traffic monitor worker loop exited.")

    def process_single_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: float,
        cfg: RuntimeConfig | None = None,
        loop_start: float | None = None,
        fps_ema: float = 0.0,
    ) -> tuple[np.ndarray, dict]:
        """Run detection, ByteTrack, counting, speed estimation, alerts, and rendering."""
        cfg = cfg or self.get_config()
        t0 = loop_start or time.perf_counter()
        if self.detector is None:
            self.initialize_detector()
        if self.detector is None:
            raise RuntimeError(self.detector_error or "Detector unavailable")

        h, w = frame.shape[:2]
        det_out = self.detector.detect(
            frame,
            roi_enabled=cfg.roi_enabled,
            roi_polygon=cfg.roi_polygon,
        )
        tracks = self.tracker.update(det_out.detections, timestamp_sec)
        crossings = self.counter.update(
            tracks=tracks,
            frame_width=w,
            frame_height=h,
            start_line=cfg.start_line,
            exit_line=cfg.exit_line,
            timestamp_sec=timestamp_sec,
        )

        # Estimate speeds
        speeds: list[float] = []
        for track in tracks:
            cross_ts = self.counter.line_cross_timestamps.get(track.tracking_id)
            est = self.speed_estimator.estimate(
                track=track,
                frame_width=w,
                frame_height=h,
                config=cfg,
                cross_timestamps=cross_ts,
            )
            if est.speed_kmh is not None:
                speeds.append(est.speed_kmh)

        # Evaluate overspeed alerts
        new_alerts = self.alert_manager.evaluate(
            tracks=tracks,
            speed_limit_kmh=cfg.speed_limit_kmh,
            calibration_mode=cfg.calibration_mode,
            current_ts_sec=timestamp_sec,
            cooldown_seconds=cfg.alert_cooldown_seconds,
        )

        # Persist crossings, alerts, and vehicle lifecycle
        self._persist_events(tracks, crossings, new_alerts)

        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with self._lock:
            self._processed_frames += 1
            self._inference_ms = round(det_out.inference_ms, 1)
            self._total_latency_ms = total_latency_ms

            display_fps = round(fps_ema, 1) if fps_ema > 0 else round(1000.0 / max(1.0, total_latency_ms), 1)
            summary_for_hud = self.counter.get_summary()
            summary_for_hud["overspeed_count"] = self.alert_manager.total_alerts

            tracked_payload = [
                {
                    "tracking_id": t.tracking_id,
                    "vehicle_type": t.vehicle_type,
                    "confidence": round(t.confidence, 2),
                    "bbox": [round(v, 1) for v in t.bbox],
                    "speed_kmh": t.speed_kmh,
                    "is_overspeeding": t.is_overspeeding,
                    "trajectory": list(t.trajectory),
                }
                for t in tracks
            ]

            annotated = render_annotated_frame(
                frame=frame,
                tracked_vehicles=tracked_payload,
                config=cfg,
                summary_stats=summary_for_hud,
                fps=display_fps,
                latency_ms=total_latency_ms,
            )

            avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else 0.0
            max_speed = round(max(speeds), 1) if speeds else 0.0
            self._telemetry_history.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "active_vehicles": len(tracks),
                    "total_crossed": summary_for_hud["total_crossed"],
                    "avg_speed_kmh": avg_speed,
                    "fps": display_fps,
                }
            )

        snapshot = self.get_live_stats(active_tracks=tracks, avg_speed=avg_speed, max_speed=max_speed)
        return annotated, snapshot

    def _persist_events(self, tracks: list[TrackState], crossings, new_alerts) -> None:
        """Write crossings and overspeed alerts immediately, batching vehicle updates."""
        for t in tracks:
            self._pending_vehicle_updates[t.tracking_id] = t

        now_mono = time.monotonic()
        should_flush_vehicles = (now_mono - self._last_db_vehicle_sync) >= 2.0

        if not crossings and not new_alerts and not should_flush_vehicles:
            return

        try:
            with session_scope(SessionLocal) as session:
                repo = TrafficRepository(session)
                for ev in crossings:
                    if ev.counted_in_total:
                        repo.record_traffic_count(
                            vehicle_type=ev.vehicle_type,
                            direction=ev.direction,
                            count=1,
                        )
                for alert in new_alerts:
                    repo.record_overspeed_event(
                        tracking_id=alert.tracking_id,
                        vehicle_type=alert.vehicle_type,
                        estimated_speed=alert.estimated_speed,
                        speed_limit=alert.speed_limit,
                        calibration_mode=alert.calibration_mode,
                        timestamp=alert.timestamp,
                    )
                if should_flush_vehicles and self._pending_vehicle_updates:
                    for tr in self._pending_vehicle_updates.values():
                        repo.upsert_vehicle(
                            tracking_id=tr.tracking_id,
                            vehicle_type=tr.vehicle_type,
                            speed_kmh=tr.speed_kmh,
                            is_overspeeding=tr.is_overspeeding,
                        )
                    self._pending_vehicle_updates.clear()
                    self._last_db_vehicle_sync = now_mono
        except Exception as exc:
            logger.error("Failed persisting traffic events to SQLite: %s", exc)

    def _flush_pending_vehicles(self, force: bool = False) -> None:
        if not self._pending_vehicle_updates:
            return
        if not force and (time.monotonic() - self._last_db_vehicle_sync) < 2.0:
            return
        try:
            with session_scope(SessionLocal) as session:
                repo = TrafficRepository(session)
                for tr in self._pending_vehicle_updates.values():
                    repo.upsert_vehicle(
                        tracking_id=tr.tracking_id,
                        vehicle_type=tr.vehicle_type,
                        speed_kmh=tr.speed_kmh,
                        is_overspeeding=tr.is_overspeeding,
                    )
                self._pending_vehicle_updates.clear()
                self._last_db_vehicle_sync = time.monotonic()
        except Exception as exc:
            logger.error("Failed flushing vehicle updates: %s", exc)

    def get_live_stats(
        self,
        active_tracks: list[TrackState] | None = None,
        avg_speed: float | None = None,
        max_speed: float | None = None,
    ) -> dict:
        """Assemble full real-time telemetry snapshot for REST and WebSocket consumers."""
        with self._lock:
            now = time.monotonic()
            if (now - self._last_gpu_poll) >= 1.0:
                active_dev = self.detector.active_device if self.detector else self.config.device
                self._cached_gpu = get_gpu_telemetry(active_dev).to_dict()
                self._last_gpu_poll = now

            tracks = active_tracks if active_tracks is not None else []
            current_by_type = {k: 0 for k in VEHICLE_CATEGORIES}
            active_list = []
            computed_speeds = []
            for t in tracks:
                key = t.vehicle_type if t.vehicle_type in current_by_type else "car"
                current_by_type[key] += 1
                if t.speed_kmh is not None:
                    computed_speeds.append(t.speed_kmh)
                active_list.append(
                    {
                        "tracking_id": t.tracking_id,
                        "vehicle_type": t.vehicle_type,
                        "confidence": round(t.confidence, 2),
                        "speed_kmh": t.speed_kmh,
                        "is_overspeeding": t.is_overspeeding,
                    }
                )

            if avg_speed is None:
                avg_speed = round(sum(computed_speeds) / len(computed_speeds), 1) if computed_speeds else 0.0
            if max_speed is None:
                max_speed = round(max(computed_speeds), 1) if computed_speeds else 0.0

            count_summary = self.counter.get_summary()
            return {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "app_name": self.settings.app_name,
                "processing_status": self.processing_status,
                "camera_status": self.camera_status,
                "source_type": self.source_type,
                "source_location": self.source_location,
                "last_error": self.last_error,
                "model": {
                    "name": self.config.yolo_model,
                    "device": self.detector.active_device if self.detector else "pending",
                    "device_status": self.detector.device_status if self.detector else (self.detector_error or "not loaded"),
                    "imgsz": self.config.imgsz,
                    "confidence_threshold": self.config.confidence_threshold,
                },
                "performance": {
                    "fps": self._fps,
                    "inference_ms": self._inference_ms,
                    "total_latency_ms": self._total_latency_ms,
                    "processed_frames": self._processed_frames,
                },
                "gpu": self._cached_gpu,
                "counts": count_summary,
                "current_detected": {
                    "total": len(tracks),
                    **current_by_type,
                },
                "speed": {
                    "average_kmh": avg_speed,
                    "max_kmh": max_speed,
                    "speed_limit_kmh": self.config.speed_limit_kmh,
                    "calibration_mode": self.config.calibration_mode,
                    "is_calibrated": self.config.calibration_mode != "uncalibrated",
                    "line_distance_meters": self.config.line_distance_meters,
                },
                "overspeed_alerts_count": self.alert_manager.total_alerts,
                "recent_alerts": [a.to_dict() for a in list(self.alert_manager.recent_alerts)[:15]],
                "active_vehicles": active_list,
                "telemetry_history": list(self._telemetry_history),
            }

    def shutdown(self) -> None:
        """Gracefully stop background tasks and release resources."""
        logger.info("Shutting down TrafficMonitorEngine...")
        self.stop_stream()
