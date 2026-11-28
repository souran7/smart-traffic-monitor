"""Camera Configuration page: video/webcam/RTSP sources, counting lines, and speed calibration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendClient, get_backend_base_url


def render(client: BackendClient) -> None:
    """Render Camera Sources, Counting Lines, and Road Calibration controls."""
    st.markdown("## Camera & Road Calibration Configuration")
    st.caption("Configure video inputs, saved CCTV cameras, virtual counting lines, and distance calibration.")

    tab_src, tab_lines, tab_saved = st.tabs(
        ["📹 Video / Webcam / RTSP Source", "📏 Counting Lines & Speed Calibration", "🗂 Saved Camera Sources"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Active Video Source Management
    # ------------------------------------------------------------------
    with tab_src:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Upload Recorded Traffic Video")
            uploaded = st.file_uploader(
                "Upload MP4, AVI, MOV, or MKV",
                type=["mp4", "avi", "mov", "mkv"],
            )
            if uploaded is not None and st.button("Upload & Start Processing", type="primary"):
                try:
                    info = client.upload_video(uploaded.name, uploaded.getvalue())
                    client.start_stream("video", info["path"], reset_counters=True)
                    st.success(f"Uploaded and started: {info['name']}")
                except Exception as exc:
                    st.error(f"Upload/start failed: {exc}")

            st.markdown("#### Select Existing Video")
            try:
                videos = client.list_videos()
            except Exception:
                videos = []
            if videos:
                vid_map = {f"{v['name']} ({v['size_mb']} MB)": v["path"] for v in videos}
                chosen = st.selectbox("Local videos/", list(vid_map.keys()))
                if st.button("Start Selected Video"):
                    try:
                        client.start_stream("video", vid_map[chosen], reset_counters=True)
                        st.success(f"Started {chosen}")
                    except Exception as exc:
                        st.error(str(exc))
            else:
                st.info("No videos found in videos/ directory yet.")

        with c_right:
            st.markdown("#### Live Webcam")
            if st.button("Scan Connected Webcams"):
                try:
                    cams = client.list_webcams()
                    st.session_state["detected_webcams"] = cams
                except Exception as exc:
                    st.error(f"Webcam scan failed: {exc}")

            detected = st.session_state.get("detected_webcams", [])
            if detected:
                cam_opts = {c["name"]: str(c["index"]) for c in detected}
                sel_cam = st.selectbox("Detected Devices", list(cam_opts.keys()))
                webcam_idx = cam_opts[sel_cam]
            else:
                webcam_idx = st.text_input("Webcam Device Index", value="0")

            wb1, wb2 = st.columns(2)
            if wb1.button("Start Webcam", type="primary", use_container_width=True):
                try:
                    client.start_stream("webcam", webcam_idx, reset_counters=True)
                    st.success(f"Webcam {webcam_idx} active")
                except Exception as exc:
                    st.error(str(exc))
            if wb2.button("Stop Stream", use_container_width=True):
                client.stop_stream()
                st.info("Stream stopped")

            st.divider()
            st.markdown("#### CCTV / RTSP Stream")
            rtsp_url = st.text_input("RTSP Stream URL", placeholder="rtsp://username:password@ip:554/stream")
            rt1, rt2 = st.columns(2)
            if rt1.button("Connect RTSP", type="primary", use_container_width=True):
                try:
                    client.start_stream("rtsp", rtsp_url, reset_counters=True)
                    st.success("Connected to RTSP stream")
                except Exception as exc:
                    st.error(f"RTSP connection failed: {exc}")
            if rt2.button("Disconnect", use_container_width=True):
                client.stop_stream()
                st.info("Disconnected")

    # ------------------------------------------------------------------
    # Tab 2: Counting Lines & Speed Calibration
    # ------------------------------------------------------------------
    with tab_lines:
        try:
            cfg = client.get_config()
        except Exception as exc:
            st.error(f"Unable to fetch config: {exc}")
            return

        col_preview, col_controls = st.columns([1.2, 1.3])
        with col_preview:
            st.markdown("#### Live Line & Calibration Preview")
            snapshot_url = f"{get_backend_base_url()}/api/video/snapshot"
            st.image(snapshot_url, caption="Current frame overlay (click Apply to update)", use_container_width=True)

        with col_controls:
            st.markdown("#### Green START LINE (Normalized 0.0 - 1.0)")
            s1, s2, s3, s4 = st.columns(4)
            sx1 = s1.number_input("Start X1", 0.0, 1.0, float(cfg["start_line"]["start"]["x"]), 0.02)
            sy1 = s2.number_input("Start Y1", 0.0, 1.0, float(cfg["start_line"]["start"]["y"]), 0.02)
            sx2 = s3.number_input("Start X2", 0.0, 1.0, float(cfg["start_line"]["end"]["x"]), 0.02)
            sy2 = s4.number_input("Start Y2", 0.0, 1.0, float(cfg["start_line"]["end"]["y"]), 0.02)

            st.markdown("#### Red EXIT LINE (Normalized 0.0 - 1.0)")
            e1, e2, e3, e4 = st.columns(4)
            ex1 = e1.number_input("Exit X1", 0.0, 1.0, float(cfg["exit_line"]["start"]["x"]), 0.02)
            ey1 = e2.number_input("Exit Y1", 0.0, 1.0, float(cfg["exit_line"]["start"]["y"]), 0.02)
            ex2 = e3.number_input("Exit X2", 0.0, 1.0, float(cfg["exit_line"]["end"]["x"]), 0.02)
            ey2 = e4.number_input("Exit Y2", 0.0, 1.0, float(cfg["exit_line"]["end"]["y"]), 0.02)

            st.markdown("#### Speed Calibration Method")
            cal_modes = ["two_line", "homography", "uncalibrated"]
            cal_mode = st.selectbox(
                "Calibration Mode",
                cal_modes,
                index=cal_modes.index(cfg.get("calibration_mode", "two_line")),
                format_func=lambda m: {
                    "two_line": "Calibrated: Two-Line Distance Trap (Recommended)",
                    "homography": "Calibrated: 4-Point Perspective Homography",
                    "uncalibrated": "Uncalibrated Demo (Approximate Pixel Scale)",
                }[m],
            )

            if cal_mode == "two_line":
                line_dist = st.number_input(
                    "Real-World Distance Between START & EXIT Lines (meters)",
                    min_value=1.0,
                    max_value=500.0,
                    value=float(cfg.get("line_distance_meters", 15.0)),
                    step=1.0,
                )
                cfg["line_distance_meters"] = line_dist
            elif cal_mode == "homography":
                st.info("Perspective Homography maps a 4-point road trapezoid (TL, TR, BR, BL) to real-world meters.")
                hcfg = cfg["homography"]
                hc1, hc2 = st.columns(2)
                hcfg["road_width_meters"] = hc1.number_input(
                    "Road Width (meters)", 1.0, 200.0, float(hcfg["road_width_meters"]), 0.5
                )
                hcfg["road_length_meters"] = hc2.number_input(
                    "Road Zone Length (meters)", 1.0, 500.0, float(hcfg["road_length_meters"]), 1.0
                )
                pts = hcfg["image_points"]
                labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
                for i, lbl in enumerate(labels):
                    p1, p2 = st.columns(2)
                    pts[i]["x"] = p1.number_input(f"{lbl} X", 0.0, 1.0, float(pts[i]["x"]), 0.02, key=f"hx_{i}")
                    pts[i]["y"] = p2.number_input(f"{lbl} Y", 0.0, 1.0, float(pts[i]["y"]), 0.02, key=f"hy_{i}")
            else:
                st.warning(
                    "Uncalibrated Demo Mode uses an approximate pixel-to-meter scale without perspective correction. "
                    "Use Two-Line or Homography calibration for accurate km/h readings."
                )
                cfg["uncalibrated_px_per_meter"] = st.number_input(
                    "Approximate Pixels per Meter",
                    min_value=1.0,
                    max_value=200.0,
                    value=float(cfg.get("uncalibrated_px_per_meter", 14.0)),
                    step=1.0,
                )

            roi_enabled = st.checkbox("Enable Counting Region (ROI Polygon Filter)", value=bool(cfg.get("roi_enabled", False)))

            if st.button("Apply Calibration & Lines", type="primary"):
                cfg["start_line"] = {"start": {"x": sx1, "y": sy1}, "end": {"x": sx2, "y": sy2}}
                cfg["exit_line"] = {"start": {"x": ex1, "y": ey1}, "end": {"x": ex2, "y": ey2}}
                cfg["calibration_mode"] = cal_mode
                cfg["roi_enabled"] = roi_enabled
                cfg["show_roi"] = roi_enabled
                try:
                    client.update_config(cfg)
                    st.success("Line and speed calibration saved and applied live!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed saving configuration: {exc}")

    # ------------------------------------------------------------------
    # Tab 3: Saved Camera Sources (SQLite)
    # ------------------------------------------------------------------
    with tab_saved:
        st.markdown("#### Add / Update Saved Camera Source")
        with st.form("save_camera_form"):
            fc1, fc2, fc3 = st.columns([1.3, 1.0, 2.2])
            cam_name = fc1.text_input("Camera Name", placeholder="Highway Gate Cam 01")
            cam_type = fc2.selectbox("Source Type", ["video", "webcam", "rtsp"])
            cam_url = fc3.text_input("File Path / Webcam Index / RTSP URL", placeholder="rtsp://...")
            submitted = st.form_submit_button("Save Camera Source", type="primary")
            if submitted:
                try:
                    client.save_camera(cam_name, cam_type, cam_url, enabled=True)
                    st.success(f"Saved camera '{cam_name}'")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        st.markdown("#### Registered Cameras")
        try:
            cameras = client.list_cameras()
        except Exception as exc:
            st.error(str(exc))
            cameras = []

        if cameras:
            for cam in cameras:
                row1, row2, row3, row4 = st.columns([1.4, 0.8, 2.5, 1.3])
                row1.write(f"**{cam['camera_name']}**")
                row2.code(cam["source_type"])
                row3.write(cam["source_url"])
                b1, b2 = row4.columns(2)
                if b1.button("▶", key=f"start_cam_{cam['id']}", help="Start this source"):
                    try:
                        client.start_stream(cam["source_type"], cam["source_url"], reset_counters=True)
                        st.toast(f"Started {cam['camera_name']}", icon="✅")
                    except Exception as exc:
                        st.error(str(exc))
                if b2.button("🗑", key=f"del_cam_{cam['id']}", help="Delete camera"):
                    client.delete_camera(cam["id"])
                    st.rerun()
        else:
            st.info("No saved camera sources yet.")
