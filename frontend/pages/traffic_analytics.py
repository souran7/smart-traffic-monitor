"""Traffic Analytics page: historical counts, direction split, and speed breakdown."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.components.api_client import BackendClient
from frontend.components.ui_widgets import style_plotly_fig


def render(client: BackendClient) -> None:
    """Render historical traffic analytics from SQLite."""
    st.markdown("## Traffic Analytics")
    st.caption("Historical vehicle counts, directional flow, and tracked vehicle records stored in SQLite.")

    top_l, top_r = st.columns([2, 1])
    hours = top_l.selectbox("Lookback Window", [1, 6, 24, 72, 168], index=2, format_func=lambda h: f"Last {h} hours")
    if top_r.button("↻ Refresh Analytics", use_container_width=True):
        st.rerun()

    try:
        history = client.get_analytics_history(hours=hours)
        vehicles = client.list_vehicles(limit=500)
        overspeeds = client.list_overspeed_events(limit=500)
    except Exception as exc:
        st.error(f"Failed loading analytics from backend: {exc}")
        return

    summary = history.get("summary", {})
    by_type = summary.get("by_type", {})
    by_dir = summary.get("by_direction", {})
    events = history.get("events", [])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Crossings", summary.get("total_crossings", 0))
    k2.metric("Incoming Flow", by_dir.get("incoming", 0))
    k3.metric("Outgoing Flow", by_dir.get("outgoing", 0))
    k4.metric("Unique Vehicles Logged", len(vehicles))
    k5.metric("Overspeed Events", len(overspeeds))

    c1, c2 = st.columns([1.6, 1])
    with c1:
        if events:
            df = pd.DataFrame(events)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["bucket"] = df["timestamp"].dt.floor("min")
            agg = df.groupby(["bucket", "vehicle_type"], as_index=False)["count"].sum()
            fig_ts = px.line(
                agg,
                x="bucket",
                y="count",
                color="vehicle_type",
                markers=True,
                color_discrete_map={
                    "car": "#00E676",
                    "motorcycle": "#00CEEB",
                    "bus": "#FFB800",
                    "truck": "#A855F7",
                },
            )
            st.plotly_chart(style_plotly_fig(fig_ts, "Traffic Volume Over Time", height=340), use_container_width=True)
        else:
            st.info("No historical line-crossing events recorded in this window yet.")

    with c2:
        labels = [k.title() for k in ("car", "motorcycle", "bus", "truck")]
        values = [by_type.get(k, 0) for k in ("car", "motorcycle", "bus", "truck")]
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.55,
                    marker=dict(colors=["#00E676", "#00CEEB", "#FFB800", "#A855F7"]),
                )
            ]
        )
        st.plotly_chart(style_plotly_fig(fig_pie, "Vehicle Class Distribution", height=340), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_dir = go.Figure(
            data=[
                go.Bar(
                    x=["Incoming", "Outgoing"],
                    y=[by_dir.get("incoming", 0), by_dir.get("outgoing", 0)],
                    marker_color=["#00CEEB", "#FFB800"],
                )
            ]
        )
        st.plotly_chart(style_plotly_fig(fig_dir, "Directional Traffic Split", height=300), use_container_width=True)

    with c4:
        if vehicles:
            df_v = pd.DataFrame(vehicles)
            valid_spd = df_v.dropna(subset=["max_speed_kmh"])
            if not valid_spd.empty:
                fig_hist = px.histogram(
                    valid_spd,
                    x="max_speed_kmh",
                    color="vehicle_type",
                    nbins=20,
                    color_discrete_map={
                        "car": "#00E676",
                        "motorcycle": "#00CEEB",
                        "bus": "#FFB800",
                        "truck": "#A855F7",
                    },
                )
                st.plotly_chart(style_plotly_fig(fig_hist, "Peak Vehicle Speed Distribution (km/h)", height=300), use_container_width=True)
            else:
                st.info("Speed samples will appear once vehicles traverse the calibrated zone.")
        else:
            st.info("No tracked vehicle records in database yet.")

    st.markdown("### Tracked Vehicle Registry")
    if vehicles:
        df_v = pd.DataFrame(vehicles)
        st.dataframe(df_v, use_container_width=True, hide_index=True, height=300)
    else:
        st.info("No vehicles persisted yet.")
