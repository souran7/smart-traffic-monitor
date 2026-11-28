"""Database layer for Smart Traffic Monitor."""

from backend.database.database import Base, SessionLocal, get_db, init_db
from backend.database.models import CameraSource, OverspeedEvent, TrafficCount, Vehicle
from backend.database.repository import TrafficRepository

__all__ = [
    "Base",
    "SessionLocal",
    "get_db",
    "init_db",
    "Vehicle",
    "TrafficCount",
    "OverspeedEvent",
    "CameraSource",
    "TrafficRepository",
]
