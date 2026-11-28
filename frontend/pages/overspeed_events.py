"""Overspeed Events page: violation log, filtering, scatter chart, and CSV export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.components.api_client import BackendClient
from frontend.components.ui_widgets import style_plotly_fig


def render(client: BackendClient) -> None:
    """Render Overspeed Events management and analytics page."""
    st.markdown("## Overspeed Events")
    st.caption("Violations recorded when estimated vehicle speed exceeds the configured threshold.")

    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1, 1])
    vtype = f1.selectbox("Vehicle Type", ["all", "car", "motorcycle", "bus", "truck"])
    min_spd = f2.number_input("Minimum Speed (km/h)", min_value=0.0, max_value=240.0, value=0.0, step=5.0)
    limit = f3.selectbox("Max Rows", [50, 100, 250, 500], index=1)
    if f4.button("↻ Refresh", use_container_width=True):
        st.rerun()

    try:
        events = client.list_overspeed_events(limit=limit, vehicle_type=vtype, min_speed=min_spd)
    except Exception as exc:
        st.error(f"Failed loading overspeed events: {exc}")
        return

    if not events:
        st.success("No overspeed events matching the current filter.")
        return

    df = pd.DataFrame(events)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Violations Shown", len(df))
    k2.metric("Peak Speed", f"{df['estimated_speed'].max():.1f} km/h")
    k3.metric("Average Violation Speed", f"{df['estimated_speed'].mean():.1f} km/h")
    k4.metric("Top Violator Class", str(df["vehicle_type"].mode().iloc[0]).upper())

    fig = px.scatter(
        df,
        x="timestamp",
        y="estimated_speed",
        color="vehicle_type",
        size="estimated_speed",
        hover_data=["tracking_id", "speed_limit", "calibration_mode"],
        color_discrete_map={
            "car": "#FF3B30",
            "motorcycle": "#FFB800",
            "bus": "#00CEEB",
            "truck": "#A855F7",
        },
    )
    if not df["speed_limit"].empty:
        fig.add_hline(
            y=float(df["speed_limit"].iloc[0]),
            line_dash="dash",
            line_color="#FFB800",
            annotation_text="Speed Limit",
        )
    st.plotly_chart(style_plotly_fig(fig, "Overspeed Violations Timeline", height=320), use_container_width=True)

    act_l, act_r, _ = st.columns([1.2, 1.2, 3])
    try:
        csv_bytes = client.export_overspeed_csv()
        act_l.download_button(
            "⬇ Export CSV",
            data=csv_bytes,
            file_name="overspeed_events.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        pass

    if act_r.button("🗑 Clear Events", use_container_width=True):
        try:
            res = client.clear_overspeed_events()
            st.toast(f"Cleared {res.get('deleted', 0)} events", icon="🗑")
            st.rerun()
        except Exception as exc:
            st.error(f"Failed clearing events: {exc}")

    st.dataframe(df, use_container_width=True, hide_index=True, height=340)
