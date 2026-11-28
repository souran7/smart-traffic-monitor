"""Control-room frame rendering for bounding boxes, counting lines, trails, and HUD."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from config.settings import RuntimeConfig

# BGR colors matching the dark control-room aesthetic
COLOR_GREEN = (118, 230, 0)       # #00E676 normal detection & START LINE
COLOR_RED = (48, 59, 255)         # #FF3B30 overspeed alert & EXIT LINE
COLOR_AMBER = (0, 184, 255)       # #FFB800 warning / uncalibrated badge
COLOR_CYAN = (235, 206, 0)        # #00CEEB telemetry accents
COLOR_WHITE = (245, 247, 250)
COLOR_DARK_BG = (18, 22, 28)
COLOR_TRAIL = (180, 220, 60)
COLOR_ROI = (255, 190, 40)


def _norm_to_px(x_norm: float, y_norm: float, width: int, height: int) -> tuple[int, int]:
    return (
        int(max(0, min(width - 1, round(x_norm * width)))),
        int(max(0, min(height - 1, round(y_norm * height)))),
    )


def _draw_corner_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    overspeed: bool = False,
) -> None:
    """Draw sleek bounding box with emphasized corners."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if overspeed else 1, cv2.LINE_AA)
    corner_len = max(10, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
    t = thickness + (1 if overspeed else 0)
    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, t, cv2.LINE_AA)


def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_WHITE,
    font_scale: float = 0.48,
) -> None:
    """Render readable pill badge above or below a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 6, 4
    h_img, w_img = frame.shape[:2]

    box_y1 = max(0, y - th - 2 * pad_y)
    box_y2 = min(h_img - 1, box_y1 + th + 2 * pad_y)
    box_x1 = max(0, min(x, w_img - tw - 2 * pad_x - 1))
    box_x2 = min(w_img - 1, box_x1 + tw + 2 * pad_x)

    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), bg_color, -1)
    cv2.putText(
        frame,
        text,
        (box_x1 + pad_x, box_y2 - pad_y - baseline // 2),
        font,
        font_scale,
        text_color,
        1,
        cv2.LINE_AA,
    )


def _draw_counting_line(
    frame: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    label: str,
) -> None:
    """Draw a high-visibility virtual counting line with endpoint markers and label."""
    cv2.line(frame, p1, p2, (10, 10, 10), 6, cv2.LINE_AA)
    cv2.line(frame, p1, p2, color, 3, cv2.LINE_AA)
    cv2.circle(frame, p1, 6, color, -1, cv2.LINE_AA)
    cv2.circle(frame, p2, 6, color, -1, cv2.LINE_AA)

    mid_x = (p1[0] + p2[0]) // 2
    mid_y = (p1[1] + p2[1]) // 2
    _draw_label_pill(frame, label, mid_x - 55, mid_y - 6, COLOR_DARK_BG, color, 0.50)


def render_annotated_frame(
    frame: np.ndarray,
    tracked_vehicles: Sequence[dict],
    config: RuntimeConfig,
    summary_stats: dict,
    fps: float,
    latency_ms: float,
) -> np.ndarray:
    """Render all overlays onto a copy of the input BGR frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Optional ROI polygon overlay
    if config.show_roi and config.roi_enabled and len(config.roi_polygon) >= 3:
        pts = np.array(
            [_norm_to_px(pt.x, pt.y, w, h) for pt in config.roi_polygon],
            dtype=np.int32,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], (40, 35, 15))
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
        cv2.polylines(canvas, [pts], True, COLOR_ROI, 2, cv2.LINE_AA)

    # 2. Virtual counting / calibration lines
    s_p1 = _norm_to_px(config.start_line.start.x, config.start_line.start.y, w, h)
    s_p2 = _norm_to_px(config.start_line.end.x, config.start_line.end.y, w, h)
    e_p1 = _norm_to_px(config.exit_line.start.x, config.exit_line.start.y, w, h)
    e_p2 = _norm_to_px(config.exit_line.end.x, config.exit_line.end.y, w, h)

    start_cnt = summary_stats.get("line_counts", {}).get("start_line", 0)
    exit_cnt = summary_stats.get("line_counts", {}).get("exit_line", 0)
    _draw_counting_line(canvas, s_p1, s_p2, COLOR_GREEN, f"START LINE [{start_cnt}]")
    _draw_counting_line(canvas, e_p1, e_p2, COLOR_RED, f"EXIT LINE [{exit_cnt}]")

    # 3. Vehicle trails, boxes, IDs, speeds, and overspeed warnings
    for veh in tracked_vehicles:
        x1, y1, x2, y2 = [int(v) for v in veh["bbox"]]
        tid = veh["tracking_id"]
        vtype = str(veh["vehicle_type"]).upper()
        conf = float(veh["confidence"])
        speed_kmh = veh.get("speed_kmh")
        is_overspeed = bool(veh.get("is_overspeeding", False))
        trajectory = veh.get("trajectory") or []

        box_color = COLOR_RED if is_overspeed else COLOR_GREEN

        # Motion trail
        if config.show_trajectories and len(trajectory) >= 2:
            trail_pts = np.array([[int(px), int(py)] for px, py in trajectory], dtype=np.int32)
            cv2.polylines(canvas, [trail_pts], False, COLOR_RED if is_overspeed else COLOR_TRAIL, 2, cv2.LINE_AA)

        _draw_corner_box(canvas, x1, y1, x2, y2, box_color, thickness=2, overspeed=is_overspeed)

        speed_str = f" | {speed_kmh:.1f} km/h" if speed_kmh is not None else ""
        if is_overspeed and speed_kmh is not None:
            label = f"OVERSPEED! #{tid} {vtype} | {speed_kmh:.1f} km/h"
            pill_bg = (25, 25, 195)
        else:
            label = f"#{tid} {vtype} {conf:.2f}{speed_str}"
            pill_bg = (22, 34, 28)

        _draw_label_pill(canvas, label, x1, max(22, y1), pill_bg, COLOR_WHITE, 0.48)

        # Ground contact dot
        cx = (x1 + x2) // 2
        cv2.circle(canvas, (cx, y2), 4, box_color, -1, cv2.LINE_AA)

    # 4. Control-room HUD overlay
    if config.show_hud:
        overlay = canvas.copy()
        hud_w = min(w - 20, 510)
        cv2.rectangle(overlay, (12, 12), (12 + hud_w, 86), (12, 16, 22), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (12, 12), (12 + hud_w, 86), (55, 70, 88), 1)

        cal_mode = config.calibration_mode
        if cal_mode == "two_line":
            cal_label = f"CALIBRATED: Two-Line ({config.line_distance_meters:.1f}m)"
            cal_color = COLOR_GREEN
        elif cal_mode == "homography":
            cal_label = "CALIBRATED: Perspective Homography"
            cal_color = COLOR_CYAN
        else:
            cal_label = "UNCALIBRATED DEMO (Approx. Scale)"
            cal_color = COLOR_AMBER

        in_cnt = summary_stats.get("incoming_count", 0)
        out_cnt = summary_stats.get("outgoing_count", 0)
        active_cnt = len(tracked_vehicles)
        overspeed_cnt = summary_stats.get("overspeed_count", 0)

        cv2.putText(
            canvas,
            f"SMART TRAFFIC MONITOR  |  FPS: {fps:.1f}  |  LATENCY: {latency_ms:.0f}ms",
            (22, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"ACTIVE: {active_cnt}   IN: {in_cnt}   OUT: {out_cnt}   LIMIT: {config.speed_limit_kmh:.0f} km/h   ALERTS: {overspeed_cnt}",
            (22, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (195, 208, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            cal_label,
            (22, 77),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            cal_color,
            1,
            cv2.LINE_AA,
        )

    return canvas
