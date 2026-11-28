"""Reusable dark control-room HTML/WebSocket viewport and Plotly chart helpers."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from frontend.components.api_client import get_backend_base_url, get_backend_ws_url


def style_plotly_fig(fig: go.Figure, title: str = "", height: int = 310) -> go.Figure:
    """Apply consistent dark traffic control-room styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E2E8F0")),
        paper_bgcolor="#111722",
        plot_bgcolor="#0C1118",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=40, r=20, t=42 if title else 18, b=36),
        legend=dict(
            bgcolor="rgba(17,23,34,0.8)",
            bordercolor="#243042",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#243042"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#243042"),
    )
    return fig


def render_live_control_room_viewport(height: int = 635) -> None:
    """Render the zero-flicker MJPEG + WebSocket real-time monitoring viewport.

    Includes:
    - TOP SECTION: SMART TRAFFIC MONITOR title, Camera status, Processing status, FPS, Latency, GPU usage.
    - MAIN VIDEO SECTION: Live MJPEG stream with bounding boxes, IDs, labels, START/EXIT lines.
    - STATISTICS PANEL: Total vehicles, Cars, Motorcycles, Buses, Trucks, Avg speed, Overspeed alerts + live ticker.
    """
    http_base = get_backend_base_url()
    ws_base = get_backend_ws_url()

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Inter, system-ui, sans-serif; }}
  body {{ background: transparent; color: #f1f5f9; }}
  .top-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; background: linear-gradient(90deg, #0d131d, #131c2a);
    border: 1px solid #243042; border-radius: 10px; padding: 10px 16px; margin-bottom: 12px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .pulse-dot {{
    width: 10px; height: 10px; border-radius: 50%; background: #00e676;
    box-shadow: 0 0 10px #00e676;
  }}
  .brand-title {{ font-size: 15px; font-weight: 800; letter-spacing: 0.10em; color: #f8fafc; }}
  .brand-sub {{ font-size: 11px; color: #94a3b8; }}
  .top-metrics {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 11px; font-weight: 700; border: 1px solid #2b3a4f;
    background: #0f1622; color: #cbd5e1;
  }}
  .pill.green {{ border-color: rgba(0,230,118,0.4); background: rgba(0,230,118,0.12); color: #00e676; }}
  .pill.amber {{ border-color: rgba(255,184,0,0.45); background: rgba(255,184,0,0.12); color: #ffb800; }}
  .pill.red {{ border-color: rgba(255,59,48,0.45); background: rgba(255,59,48,0.15); color: #ff574d; }}
  .pill.cyan {{ border-color: rgba(0,206,235,0.4); background: rgba(0,206,235,0.12); color: #00ceeb; }}

  .grid {{
    display: grid; grid-template-columns: minmax(0, 2.35fr) minmax(290px, 1fr); gap: 12px;
  }}
  @media (max-width: 960px) {{
    .grid {{ grid-template-columns: 1fr; }}
  }}

  .video-card {{
    background: #0b0f16; border: 1px solid #243042; border-radius: 10px; overflow: hidden;
    display: flex; flex-direction: column;
  }}
  .video-header {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 12px; background: #101722; border-bottom: 1px solid #1e293b; font-size: 12px;
  }}
  .video-wrap {{
    position: relative; width: 100%; background: #070a0f; display: flex;
    align-items: center; justify-content: center; min-height: 460px; max-height: 520px;
  }}
  .video-wrap img {{
    width: 100%; height: 100%; max-height: 520px; object-fit: contain; display: block;
  }}

  .stats-panel {{
    display: flex; flex-direction: column; gap: 10px;
  }}
  .card {{
    background: #111722; border: 1px solid #243042; border-radius: 10px; padding: 12px;
  }}
  .card-title {{
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: #94a3b8; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
  }}
  .kpi {{
    background: #0c1118; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px;
  }}
  .kpi-label {{ font-size: 10px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-val {{ font-size: 20px; font-weight: 800; color: #f8fafc; margin-top: 2px; }}
  .kpi-val.green {{ color: #00e676; }}
  .kpi-val.red {{ color: #ff4d43; }}
  .kpi-val.amber {{ color: #ffb800; }}
  .kpi-val.cyan {{ color: #00ceeb; }}

  .cat-row {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 8px;
  }}
  .cat-box {{
    background: #0c1118; border: 1px solid #1e293b; border-radius: 7px; padding: 7px 6px; text-align: center;
  }}
  .cat-name {{ font-size: 10px; color: #94a3b8; text-transform: uppercase; }}
  .cat-num {{ font-size: 16px; font-weight: 700; color: #e2e8f0; margin-top: 2px; }}

  .alert-list {{
    max-height: 155px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px;
  }}
  .alert-item {{
    background: rgba(255, 59, 48, 0.12); border: 1px solid rgba(255, 59, 48, 0.35);
    border-radius: 7px; padding: 7px 9px; font-size: 11px;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .alert-empty {{ font-size: 12px; color: #64748b; padding: 12px 4px; text-align: center; }}
</style>
</head>
<body>
  <div class="top-bar">
    <div class="brand">
      <div class="pulse-dot" id="status-dot"></div>
      <div>
        <div class="brand-title">SMART TRAFFIC MONITOR</div>
        <div class="brand-sub" id="source-label">Waiting for stream...</div>
      </div>
    </div>
    <div class="top-metrics">
      <span class="pill" id="cam-pill">CAM: DISCONNECTED</span>
      <span class="pill" id="proc-pill">PROC: IDLE</span>
      <span class="pill cyan" id="fps-pill">FPS: 0.0</span>
      <span class="pill" id="lat-pill">LAT: 0 ms</span>
      <span class="pill" id="gpu-pill">GPU: --</span>
    </div>
  </div>

  <div class="grid">
    <div class="video-card">
      <div class="video-header">
        <span style="font-weight:700;color:#cbd5e1;">LIVE SURVEILLANCE FEED</span>
        <span id="cal-badge" class="pill green">CALIBRATED</span>
      </div>
      <div class="video-wrap">
        <img id="live-stream" src="{http_base}/api/video/feed" alt="Live Traffic Stream" />
      </div>
    </div>

    <div class="stats-panel">
      <div class="card">
        <div class="card-title">
          <span>TRAFFIC COUNTS</span>
          <span id="active-now-badge" style="color:#00e676;">0 ACTIVE</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi">
            <div class="kpi-label">Line Crossings</div>
            <div class="kpi-val green" id="val-total-crossed">0</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Unique Tracked</div>
            <div class="kpi-val" id="val-unique">0</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Incoming</div>
            <div class="kpi-val cyan" id="val-in">0</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Outgoing</div>
            <div class="kpi-val amber" id="val-out">0</div>
          </div>
        </div>
        <div class="cat-row">
          <div class="cat-box"><div class="cat-name">Cars</div><div class="cat-num" id="val-car">0</div></div>
          <div class="cat-box"><div class="cat-name">Moto</div><div class="cat-num" id="val-moto">0</div></div>
          <div class="cat-box"><div class="cat-name">Bus</div><div class="cat-num" id="val-bus">0</div></div>
          <div class="cat-box"><div class="cat-name">Truck</div><div class="cat-num" id="val-truck">0</div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>SPEED &amp; ENFORCEMENT</span>
          <span id="limit-label" style="color:#94a3b8;">LIMIT: 60 km/h</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi">
            <div class="kpi-label">Avg Speed</div>
            <div class="kpi-val cyan" id="val-avg-spd">0.0 km/h</div>
          </div>
          <div class="kpi">
            <div class="kpi-label">Overspeed Alerts</div>
            <div class="kpi-val red" id="val-alerts">0</div>
          </div>
        </div>
      </div>

      <div class="card" style="flex:1;">
        <div class="card-title">
          <span>RECENT OVERSPEED WARNINGS</span>
          <span style="color:#ff4d43;">LIVE</span>
        </div>
        <div class="alert-list" id="alert-list">
          <div class="alert-empty">No overspeed violations detected</div>
        </div>
      </div>
    </div>
  </div>

<script>
  const wsUrl = "{ws_base}/ws/live";
  let socket = null;

  function setPill(el, text, cls) {{
    el.textContent = text;
    el.className = "pill " + cls;
  }}

  function applyStats(d) {{
    if (!d) return;
    const cam = (d.camera_status || "disconnected").toUpperCase();
    const proc = (d.processing_status || "idle").toUpperCase();
    const camCls = cam === "CONNECTED" ? "green" : (cam === "RECONNECTING" ? "amber" : (cam === "ERROR" ? "red" : ""));
    const procCls = proc === "RUNNING" ? "green" : (proc === "RECONNECTING" ? "amber" : (proc === "ERROR" ? "red" : ""));

    setPill(document.getElementById("cam-pill"), "CAM: " + cam, camCls);
    setPill(document.getElementById("proc-pill"), "PROC: " + proc, procCls);

    const dot = document.getElementById("status-dot");
    dot.style.background = proc === "RUNNING" ? "#00e676" : (proc === "ERROR" ? "#ff3b30" : "#ffb800");
    dot.style.boxShadow = "0 0 10px " + dot.style.background;

    const src = d.source_type ? `${{d.source_type.toUpperCase()}} :: ${{d.source_location || ""}}` : "No active source selected";
    document.getElementById("source-label").textContent = src;

    const perf = d.performance || {{}};
    document.getElementById("fps-pill").textContent = `FPS: ${{(perf.fps || 0).toFixed(1)}}`;
    document.getElementById("lat-pill").textContent = `LAT: ${{(perf.total_latency_ms || 0).toFixed(0)}} ms`;

    const gpu = d.gpu || {{}};
    if (gpu.gpu_available) {{
      const u = gpu.gpu_utilization_pct !== null && gpu.gpu_utilization_pct !== undefined ? `${{gpu.gpu_utilization_pct.toFixed(0)}}%` : "CUDA";
      const vram = gpu.memory_used_mb ? ` (${{Math.round(gpu.memory_used_mb)}}/${{Math.round(gpu.memory_total_mb)}}MB)` : "";
      setPill(document.getElementById("gpu-pill"), `GPU: ${{u}}${{vram}}`, "green");
    }} else {{
      setPill(document.getElementById("gpu-pill"), "CPU MODE", "amber");
    }}

    const spd = d.speed || {{}};
    const calBadge = document.getElementById("cal-badge");
    if (spd.is_calibrated) {{
      setPill(calBadge, `CALIBRATED (${{(spd.calibration_mode || "").toUpperCase()}})`, "green");
    }} else {{
      setPill(calBadge, "UNCALIBRATED DEMO", "amber");
    }}

    const cnt = d.counts || {{}};
    const cur = d.current_detected || {{}};
    const cbt = cnt.crossed_by_type || {{}};
    const ubt = cnt.unique_by_type || {{}};

    document.getElementById("active-now-badge").textContent = `${{cur.total || 0}} ACTIVE NOW`;
    document.getElementById("val-total-crossed").textContent = cnt.total_crossed || 0;
    document.getElementById("val-unique").textContent = cnt.total_unique_vehicles || 0;
    document.getElementById("val-in").textContent = cnt.incoming_count || 0;
    document.getElementById("val-out").textContent = cnt.outgoing_count || 0;

    document.getElementById("val-car").textContent = cbt.car || ubt.car || 0;
    document.getElementById("val-moto").textContent = cbt.motorcycle || ubt.motorcycle || 0;
    document.getElementById("val-bus").textContent = cbt.bus || ubt.bus || 0;
    document.getElementById("val-truck").textContent = cbt.truck || ubt.truck || 0;

    document.getElementById("val-avg-spd").textContent = `${{(spd.average_kmh || 0).toFixed(1)}} km/h`;
    document.getElementById("limit-label").textContent = `LIMIT: ${{(spd.speed_limit_kmh || 60).toFixed(0)}} km/h`;
    document.getElementById("val-alerts").textContent = d.overspeed_alerts_count || 0;

    const alerts = d.recent_alerts || [];
    const listEl = document.getElementById("alert-list");
    if (alerts.length === 0) {{
      listEl.innerHTML = '<div class="alert-empty">No overspeed violations detected</div>';
    }} else {{
      listEl.innerHTML = alerts.slice(0, 8).map(a => `
        <div class="alert-item">
          <div>
            <strong style="color:#ff6961;">#${{a.tracking_id}} ${{String(a.vehicle_type || "").toUpperCase()}}</strong>
            <div style="color:#cbd5e1;font-size:10px;">Limit ${{a.speed_limit}} km/h</div>
          </div>
          <div style="font-size:14px;font-weight:800;color:#ff4d43;">${{a.estimated_speed}} km/h</div>
        </div>
      `).join("");
    }}
  }}

  function connectWS() {{
    try {{
      socket = new WebSocket(wsUrl);
      socket.onmessage = (evt) => {{
        try {{ applyStats(JSON.parse(evt.data)); }} catch (e) {{}}
      }};
      socket.onclose = () => setTimeout(connectWS, 2000);
      socket.onerror = () => {{ try {{ socket.close(); }} catch (e) {{}} }};
    }} catch (e) {{
      setTimeout(connectWS, 2500);
    }}
  }}
  connectWS();
</script>
</body>
</html>
"""
    components.html(html, height=height, scrolling=False)
