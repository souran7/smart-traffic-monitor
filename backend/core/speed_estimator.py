"""Calibrated vehicle speed estimation using two-line traps and perspective homography."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from backend.core.tracker import TrackState
from config.settings import RuntimeConfig

MAX_PLAUSIBLE_SPEED_KMH = 240.0
MIN_DT_SEC = 0.03


@dataclass(slots=True)
class SpeedEstimate:
    """Speed estimation result with explicit calibration metadata."""

    speed_kmh: float | None
    calibration_mode: str
    is_calibrated: bool
    source: str  # "two_line_trap" | "homography" | "line_scale" | "uncalibrated_demo"


class SpeedEstimator:
    """Estimates real-world vehicle speed in km/h with explicit calibration tracking."""

    def __init__(self, ema_alpha: float = 0.30) -> None:
        self.ema_alpha = ema_alpha
        self._smoothed_speeds: dict[int, float] = {}
        self._trap_speeds: dict[int, float] = {}
        self._homography_matrix: np.ndarray | None = None
        self._cached_homography_key: tuple | None = None

    def reset(self) -> None:
        """Clear per-vehicle speed history."""
        self._smoothed_speeds.clear()
        self._trap_speeds.clear()
        self._homography_matrix = None
        self._cached_homography_key = None

    def _get_homography_matrix(
        self, frame_width: int, frame_height: int, config: RuntimeConfig
    ) -> np.ndarray | None:
        """Build or retrieve cached 3x3 perspective transform from image pixels to meters."""
        hcfg = config.homography
        if len(hcfg.image_points) != 4:
            return None

        key = (
            frame_width,
            frame_height,
            tuple((round(p.x, 5), round(p.y, 5)) for p in hcfg.image_points),
            round(hcfg.road_width_meters, 4),
            round(hcfg.road_length_meters, 4),
        )
        if key == self._cached_homography_key and self._homography_matrix is not None:
            return self._homography_matrix

        src = np.array(
            [[p.x * frame_width, p.y * frame_height] for p in hcfg.image_points],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [0.0, 0.0],
                [hcfg.road_width_meters, 0.0],
                [hcfg.road_width_meters, hcfg.road_length_meters],
                [0.0, hcfg.road_length_meters],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        self._homography_matrix = matrix
        self._cached_homography_key = key
        return matrix

    @staticmethod
    def _project_point(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
        pts = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def _estimate_two_line_trap(
        self,
        track: TrackState,
        cross_timestamps: dict[str, float] | None,
        line_distance_meters: float,
    ) -> float | None:
        """Compute exact average speed between START LINE and EXIT LINE crossings."""
        if track.tracking_id in self._trap_speeds:
            return self._trap_speeds[track.tracking_id]

        if not cross_timestamps:
            return None
        t_start = cross_timestamps.get("start_line")
        t_exit = cross_timestamps.get("exit_line")
        if t_start is None or t_exit is None:
            return None

        dt = abs(t_exit - t_start)
        if dt < MIN_DT_SEC:
            return None

        speed_kmh = (line_distance_meters / dt) * 3.6
        if 0.5 <= speed_kmh <= MAX_PLAUSIBLE_SPEED_KMH:
            self._trap_speeds[track.tracking_id] = speed_kmh
            return speed_kmh
        return None

    def _estimate_windowed_speed(
        self,
        track: TrackState,
        frame_width: int,
        frame_height: int,
        config: RuntimeConfig,
    ) -> tuple[float | None, bool, str]:
        """Estimate speed over a rolling time window using homography or calibrated/uncalibrated scale."""
        if len(track.timed_points) < max(2, config.min_speed_samples):
            return None, config.calibration_mode != "uncalibrated", config.calibration_mode

        # Look back ~0.4-0.8 seconds to smooth out single-frame bbox jitter
        x_now, y_now, t_now = track.timed_points[-1]
        ref_point = None
        for pt in reversed(list(track.timed_points)[:-1]):
            if (t_now - pt[2]) >= 0.25:
                ref_point = pt
                break
        if ref_point is None:
            ref_point = track.timed_points[0]

        x_old, y_old, t_old = ref_point
        dt = t_now - t_old
        if dt < MIN_DT_SEC:
            return None, config.calibration_mode != "uncalibrated", config.calibration_mode

        mode = config.calibration_mode
        if mode == "homography":
            matrix = self._get_homography_matrix(frame_width, frame_height, config)
            if matrix is not None:
                wx1, wy1 = self._project_point(matrix, x_old, y_old)
                wx2, wy2 = self._project_point(matrix, x_now, y_now)
                dist_m = math.hypot(wx2 - wx1, wy2 - wy1)
                raw_kmh = (dist_m / dt) * 3.6
                return self._clamp_and_smooth(track.tracking_id, raw_kmh), True, "homography"

        if mode == "two_line":
            # Derive approximate pixel span between midpoints of START and EXIT lines
            sx = ((config.start_line.start.x + config.start_line.end.x) / 2.0) * frame_width
            sy = ((config.start_line.start.y + config.start_line.end.y) / 2.0) * frame_height
            ex = ((config.exit_line.start.x + config.exit_line.end.x) / 2.0) * frame_width
            ey = ((config.exit_line.start.y + config.exit_line.end.y) / 2.0) * frame_height
            line_span_px = max(20.0, math.hypot(ex - sx, ey - sy))
            px_per_meter = line_span_px / max(0.5, config.line_distance_meters)
            dist_px = math.hypot(x_now - x_old, y_now - y_old)
            dist_m = dist_px / px_per_meter
            raw_kmh = (dist_m / dt) * 3.6
            return self._clamp_and_smooth(track.tracking_id, raw_kmh), True, "line_scale"

        # Uncalibrated demonstration mode: explicit disclaimer via is_calibrated=False
        dist_px = math.hypot(x_now - x_old, y_now - y_old)
        dist_m = dist_px / max(0.5, config.uncalibrated_px_per_meter)
        raw_kmh = (dist_m / dt) * 3.6
        return self._clamp_and_smooth(track.tracking_id, raw_kmh), False, "uncalibrated_demo"

    def _clamp_and_smooth(self, tracking_id: int, raw_kmh: float) -> float | None:
        if raw_kmh < 0.0 or raw_kmh > MAX_PLAUSIBLE_SPEED_KMH:
            return self._smoothed_speeds.get(tracking_id)
        if raw_kmh < 1.5:
            raw_kmh = 0.0

        prev = self._smoothed_speeds.get(tracking_id)
        smoothed = raw_kmh if prev is None else (self.ema_alpha * raw_kmh + (1.0 - self.ema_alpha) * prev)
        smoothed = round(smoothed, 1)
        self._smoothed_speeds[tracking_id] = smoothed
        return smoothed

    def estimate(
        self,
        track: TrackState,
        frame_width: int,
        frame_height: int,
        config: RuntimeConfig,
        cross_timestamps: dict[str, float] | None = None,
    ) -> SpeedEstimate:
        """Compute vehicle speed and update TrackState.speed_kmh."""
        if config.calibration_mode == "two_line":
            trap_speed = self._estimate_two_line_trap(
                track, cross_timestamps, config.line_distance_meters
            )
            if trap_speed is not None:
                rounded = round(trap_speed, 1)
                self._smoothed_speeds[track.tracking_id] = rounded
                track.speed_kmh = rounded
                return SpeedEstimate(
                    speed_kmh=rounded,
                    calibration_mode="two_line",
                    is_calibrated=True,
                    source="two_line_trap",
                )

        speed_kmh, is_calibrated, source = self._estimate_windowed_speed(
            track, frame_width, frame_height, config
        )
        track.speed_kmh = speed_kmh
        return SpeedEstimate(
            speed_kmh=speed_kmh,
            calibration_mode=config.calibration_mode,
            is_calibrated=is_calibrated,
            source=source,
        )
