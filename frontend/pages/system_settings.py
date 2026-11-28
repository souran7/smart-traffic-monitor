"""System Settings page: YOLO model selection, CUDA/CPU, ByteTrack, alerts, and DB tools."""

from __future__ import annotations

import streamlit as st

from frontend.components.api_client import BackendClient


def render(client: BackendClient) -> None:
    """Render System Settings & Hardware Acceleration controls."""
    st.markdown("## System Settings")
    st.caption("Configure YOLOv8 model variant, CUDA GPU acceleration, ByteTrack sensitivity, and alert limits.")

    try:
        cfg = client.get_config()
        health = client.health()
        models_info = client.list_models()
    except Exception as exc:
        st.error(f"Backend unreachable: {exc}")
        return

    gpu = health.get("gpu", {})
    with st.container():
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Hardware Device", gpu.get("device_name", "CPU"))
        g2.metric("CUDA Version", gpu.get("cuda_version") or "N/A")
        util = gpu.get("gpu_utilization_pct")
        g3.metric("GPU Utilization", f"{util:.0f}%" if util is not None else "N/A")
        mem_u = gpu.get("memory_used_mb")
        mem_t = gpu.get("memory_total_mb")
        g4.metric("VRAM Usage", f"{mem_u:.0f} / {mem_t:.0f} MB" if mem_u is not None and mem_t else "N/A")

    st.divider()
    with st.form("system_settings_form"):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### Deep Learning Model & Performance")
            model_options = models_info.get("models", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
            cur_model = cfg.get("yolo_model", "yolov8n.pt")
            if cur_model not in model_options:
                model_options = [cur_model] + model_options
            yolo_model = st.selectbox("YOLOv8 Model Variant", model_options, index=model_options.index(cur_model))

            device_opts = ["auto", "cuda", "cpu"]
            device = st.selectbox("Compute Device", device_opts, index=device_opts.index(cfg.get("device", "auto")))
            use_half = st.checkbox("Use FP16 Half Precision (CUDA only)", value=bool(cfg.get("use_half", True)))
            imgsz = st.select_slider("Inference Resolution (imgsz)", options=[320, 480, 640, 800, 960, 1280], value=int(cfg.get("imgsz", 640)))
            conf_th = st.slider("Detection Confidence Threshold", 0.10, 0.90, float(cfg.get("confidence_threshold", 0.35)), 0.05)
            iou_th = st.slider("NMS IoU Threshold", 0.15, 0.90, float(cfg.get("iou_threshold", 0.45)), 0.05)
            frame_skip = st.slider("Frame Skip (0 = process every frame)", 0, 5, int(cfg.get("frame_skip", 0)))

        with c2:
            st.markdown("#### ByteTrack & Speed Enforcement")
            t_act = st.slider(
                "Track Activation Threshold",
                0.05,
                0.90,
                float(cfg.get("track_activation_threshold", 0.25)),
                0.05,
            )
            lost_buf = st.slider(
                "Lost Track Buffer (frames before ID drop)",
                5,
                180,
                int(cfg.get("lost_track_buffer", 45)),
                5,
            )
            match_th = st.slider(
                "Minimum Matching Threshold",
                0.20,
                0.95,
                float(cfg.get("minimum_matching_threshold", 0.80)),
                0.05,
            )

            speed_limit = st.number_input(
                "Speed Limit (km/h)",
                min_value=10.0,
                max_value=220.0,
                value=float(cfg.get("speed_limit_kmh", 60.0)),
                step=5.0,
            )
            cooldown = st.number_input(
                "Overspeed Alert Cooldown per Vehicle (sec)",
                min_value=1.0,
                max_value=120.0,
                value=float(cfg.get("alert_cooldown_seconds", 15.0)),
                step=1.0,
            )

            st.markdown("#### Display Options")
            show_traj = st.checkbox("Show Vehicle Trajectories", value=bool(cfg.get("show_trajectories", True)))
            show_hud = st.checkbox("Show On-Video HUD Overlay", value=bool(cfg.get("show_hud", True)))
            loop_vid = st.checkbox("Loop Recorded Videos", value=bool(cfg.get("loop_video", True)))

        if st.form_submit_button("Save & Apply System Settings", type="primary"):
            cfg.update(
                {
                    "yolo_model": yolo_model,
                    "device": device,
                    "use_half": use_half,
                    "imgsz": imgsz,
                    "confidence_threshold": conf_th,
                    "iou_threshold": iou_th,
                    "frame_skip": frame_skip,
                    "track_activation_threshold": t_act,
                    "lost_track_buffer": lost_buf,
                    "minimum_matching_threshold": match_th,
                    "speed_limit_kmh": speed_limit,
                    "alert_cooldown_seconds": cooldown,
                    "show_trajectories": show_traj,
                    "show_hud": show_hud,
                    "loop_video": loop_vid,
                }
            )
            try:
                client.update_config(cfg)
                st.success("System settings saved and applied!")
            except Exception as exc:
                st.error(f"Failed applying settings: {exc}")

    st.divider()
    st.markdown("#### Database Maintenance")
    if st.button("⚠ Clear All Historical Analytics & Events (SQLite)"):
        try:
            client.clear_all_analytics()
            st.warning("Cleared all historical vehicle, traffic count, and overspeed records.")
        except Exception as exc:
            st.error(f"Database cleanup failed: {exc}")
