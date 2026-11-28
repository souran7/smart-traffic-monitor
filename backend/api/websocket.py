"""WebSocket connection manager for live traffic statistics and overspeed alerts."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

ws_router = APIRouter()


class ConnectionManager:
    """Tracks connected WebSocket clients and broadcasts live JSON telemetry."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)
        logger.info("WebSocket client connected (total=%d)", len(self._connections))

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)
        logger.info("WebSocket client disconnected (total=%d)", len(self._connections))

    async def broadcast_json(self, payload: dict) -> None:
        if not self._connections:
            return
        dead: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.discard(ws)

    def broadcast_threadsafe(self, payload: dict) -> None:
        """Schedule a broadcast safely from the background CV worker thread."""
        if self._loop is None or not self._connections or self._loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.broadcast_json(payload), self._loop)


ws_manager = ConnectionManager()


@ws_router.websocket("/ws/live")
async def live_telemetry_ws(websocket: WebSocket) -> None:
    """Stream live traffic statistics, FPS, GPU usage, and alerts over WebSocket."""
    engine = websocket.app.state.engine
    await ws_manager.connect(websocket)
    try:
        # Send immediate initial snapshot on connect
        await websocket.send_json(engine.get_live_stats())
        while True:
            # Keep alive & push periodic heartbeat even when stream is idle
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                if msg.strip().lower() == "ping":
                    await websocket.send_json(engine.get_live_stats())
            except asyncio.TimeoutError:
                await websocket.send_json(engine.get_live_stats())
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as exc:
        logger.debug("WebSocket error: %s", exc)
        ws_manager.disconnect(websocket)
