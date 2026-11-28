"""Live Monitoring page: real-time control-room stream, quick source switch, and live charts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.components.api_client import BackendClient
from frontend.components.ui_widgets import render_live_control_room_viewport, style_plotly_fig


def render(client: BackendClient) -> None:
    """Render the Live Monitoring control room view."""
    # Quick Source Switch Bar
    with st.container():
        c1, c2, c3, c4 = st.columns([1.3, 2.5, 0.9, 0.9])
        mode = c1.selectbox(
            "Input Mode",
            ["Recorded Video", "Live Webcam", "CCTV (RTSP)"],
            label_visibility="collapsed",
        )

        source_type = "video"
        source_location = ""

        if mode == "Recorded Video":
            source_type = "video"
            try:
                videos = client.list_videos()
            except Exception:
                videos = []
            if videos:
                options = {f"{v['name']} ({v['size_mb']} MB)": v["path"] for v in videos}
                selected_label = c2.selectbox(
                    "Video File",
                    list(options.keys()),
                    label_visibility="collapsed",
                )
                source_location = options[selected_label]
            else:
                source_location = c2.text_input(
                    "Video Path",
                    placeholder="No videos in videos/ — upload on Camera Configuration or enter full path",
                    label_visibility="collapsed",
                )
        elif mode == "Live Webcam":
            source_type = "webcam"
            source_location = c2.text_input(
                "Webcam Index",
                value="0",
                placeholder="Camera device index (0, 1, ...)",
                label_visibility="collapsed",
            )
        else:
            source_type = "rtsp"
            source_location = c2.text_input(
                "RTSP URL",
                placeholder="rtsp://user:password@192.168.1.50:554/stream1",
                label_visibility="collapsed",
            )

        if c3.button("▶ Start Stream", type="primary", use_container_width=True):
            try:
                client.start_stream(source_type, source_location, reset_counters=True)
                st.toast("Stream started", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to start stream: {exc}")

        if c4.button("■ Stop", use_container_width=True):
            try:
                client.stop_stream()
                st.toast("Stream stopped", icon="🛑")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to stop stream: {exc}")

    # Real-Time MJPEG + WebSocket Control Room Viewport
    render_live_control_room_viewport(height=635)

    # Bottom Section: Traffic History, Vehicle Count Chart, Speed Analytics, Recent Overspeed Events
    hdr_l, hdr_r = st.columns([4, 1])
    hdr_l.markdown("### Live Session Analytics & History")
    if hdr_r.button("↻ Refresh Charts", use_container_width=True):
        st.rerun()

    try:
        stats = client.live_stats()
    except Exception as exc:
        st.warning(f"Backend telemetry unavailable: {exc}")
        return

    history = stats.get("telemetry_history", [])
    counts = stats.get("counts", {})
    crossed_by_type = counts.get("crossed_by_type", {})
    unique_by_type = counts.get("unique_by_type", {})
    active_vehicles = stats.get("active_vehicles", [])
    recent_alerts = stats.get("recent_alerts", [])

    col_a, col_b, col_c = st.columns(3)

    # 1. Traffic History (Active vehicles & crossings over time)
    with col_a:
        fig_hist = go.Figure()
        if history:
            df_h = pd.DataFrame(history)
            fig_hist.add_trace(
                go.Scatter(
                    x=df_h["timestamp"],
                    y=df_h["active_vehicles"],
                    mode="lines",
                    name="Active Vehicles",
                    line=dict(color="#00E676", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(0,230,118,0.12)",
                )
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=df_h["timestamp"],
                    y=df_h["total_crossed"],
                    mode="lines",
                    name="Cumulative Crossed",
                    line=dict(color="#00CEEB", width=2),
                )
            )
        st.plotly_chart(style_plotly_fig(fig_hist, "Traffic Flow History"), use_container_width=True)

    # 2. Vehicle Count Breakdown
    with col_b:
        categories = ["Car", "Motorcycle", "Bus", "Truck"]
        vals_crossed = [crossed_by_type.get(c.lower(), 0) for c in categories]
        vals_unique = [unique_by_type.get(c.lower(), 0) for c in categories]
        fig_bar = go.Figure(
            data=[
                go.Bar(name="Line Crossings", x=categories, y=vals_crossed, marker_color="#00E676"),
                go.Bar(name="Unique Tracked", x=categories, y=vals_unique, marker_color="#38BDF8"),
            ]
        )
        fig_bar.update_layout(barmode="group")
        st.plotly_chart(style_plotly_fig(fig_bar, "Vehicle Count by Category"), use_container_width=True)

    # 3. Speed Analytics
    with col_c:
        fig_spd = go.Figure()
        if history:
            df_h = pd.DataFrame(history)
            fig_spd.add_trace(
                go.Scatter(
                    x=df_h["timestamp"],
                    y=df_h["avg_speed_kmh"],
                    mode="lines",
                    name="Avg Speed (km/h)",
                    line=dict(color="#FFB800", width=2),
                )
            )
            limit = stats.get("speed", {}).get("speed_limit_kmh", 60.0)
            fig_spd.add_hline(
                y=limit,
                line_dash="dash",
                line_color="#FF3B30",
                annotation_text=f"Limit {limit:.0f} km/h",
            )
        st.plotly_chart(style_plotly_fig(fig_spd, "Speed Analytics (km/h)"), use_container_width=True)

    # Active Vehicles & Recent Overspeed Events
    bot_l, bot_r = st.columns(2)
    with bot_l:
        st.markdown("#### Active Tracked Vehicles")
        if active_vehicles:
            df_act = pd.DataFrame(active_vehicles)
            df_act["vehicle_type"] = df_act["vehicle_type"].str.upper()
            st.dataframe(df_act, use_container_width=True, hide_index=True, height=220)
        else:
            st.info("No vehicles currently in frame.")

    with bot_r:
        st.markdown("#### Recent Overspeed Events")
        if recent_alerts:
            df_al = pd.DataFrame(recent_alerts)
            cols = [c for c in ["tracking_id", "vehicle_type", "estimated_speed", "speed_limit", "calibration_mode", "timestamp"] if c in df_al.columns]
            st.dataframe(df_al[cols], use_container_width=True, hide_index=True, height=220)
        else:
            st.success("No overspeed violations recorded in the current session.")
