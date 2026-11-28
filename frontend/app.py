"""Streamlit Control Room Dashboard entrypoint for Smart Traffic Monitor."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when launched via `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.api_client import BackendClient
from frontend.pages import (
    camera_configuration,
    live_monitoring,
    overspeed_events,
    system_settings,
    traffic_analytics,
)

st.set_page_config(
    page_title="SMART TRAFFIC MONITOR",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

client = BackendClient()


def _render_sidebar_header() -> None:
    st.sidebar.markdown(
        """
        <div style="padding:8px 4px 14px 4px;border-bottom:1px solid #1e293b;margin-bottom:12px;">
          <div style="font-size:1.05rem;font-weight:800;letter-spacing:0.08em;color:#f8fafc;">
            🚦 SMART TRAFFIC MONITOR
          </div>
          <div style="font-size:0.74rem;color:#94a3b8;margin-top:2px;">
            YOLOv8 + ByteTrack Control Room
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        health = client.health()
        gpu = health.get("gpu", {})
        if gpu.get("gpu_available"):
            st.sidebar.markdown(
                f'<span class="stm-badge-green">CUDA: {gpu.get("device_name", "GPU")}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.sidebar.markdown('<span class="stm-badge-amber">COMPUTE: CPU MODE</span>', unsafe_allow_html=True)
    except Exception:
        st.sidebar.markdown('<span class="stm-badge-red">BACKEND OFFLINE</span>', unsafe_allow_html=True)


_render_sidebar_header()

def page_live_monitoring() -> None:
    live_monitoring.render(client)


def page_traffic_analytics() -> None:
    traffic_analytics.render(client)


def page_overspeed_events() -> None:
    overspeed_events.render(client)


def page_camera_configuration() -> None:
    camera_configuration.render(client)


def page_system_settings() -> None:
    system_settings.render(client)


nav_pages = [
    st.Page(
        page_live_monitoring,
        title="Live Monitoring",
        url_path="live-monitoring",
        icon=":material/videocam:",
        default=True,
    ),
    st.Page(
        page_traffic_analytics,
        title="Traffic Analytics",
        url_path="traffic-analytics",
        icon=":material/analytics:",
    ),
    st.Page(
        page_overspeed_events,
        title="Overspeed Events",
        url_path="overspeed-events",
        icon=":material/speed:",
    ),
    st.Page(
        page_camera_configuration,
        title="Camera Configuration",
        url_path="camera-configuration",
        icon=":material/tune:",
    ),
    st.Page(
        page_system_settings,
        title="System Settings",
        url_path="system-settings",
        icon=":material/settings:",
    ),
]

current_page = st.navigation(nav_pages)
current_page.run()
