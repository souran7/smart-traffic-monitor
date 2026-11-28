"""FastAPI application entrypoint and lifecycle management."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router as api_router
from backend.api.websocket import ws_manager, ws_router
from backend.core.traffic_analyzer import TrafficMonitorEngine
from backend.database.database import init_db
from config.settings import configure_logging, get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite schema, engine, and WebSocket event loop cleanly."""
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()

    engine = TrafficMonitorEngine(settings=settings)
    engine.initialize_detector()
    ws_manager.set_loop(asyncio.get_running_loop())
    engine.set_stats_callback(ws_manager.broadcast_threadsafe)

    app.state.engine = engine
    logger.info("Smart Traffic Monitor backend started on %s:%s", settings.backend_host, settings.backend_port)
    try:
        yield
    finally:
        engine.shutdown()
        logger.info("Smart Traffic Monitor backend shutdown complete.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Real-time Smart Traffic Monitoring System with YOLOv8, ByteTrack, and Speed Analytics",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    app.include_router(ws_router)
    return app


app = create_app()
