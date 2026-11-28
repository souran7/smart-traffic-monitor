"""Core computer vision, tracking, counting, speed estimation, and alert modules."""

from backend.core.alert_manager import AlertManager, OverspeedAlert
from backend.core.detector import VEHICLE_CLASS_MAP, VehicleDetector, map_coco_class_id
from backend.core.speed_estimator import SpeedEstimator
from backend.core.tracker import TrackState, VehicleTracker
from backend.core.vehicle_counter import CrossingEvent, VehicleCounter

__all__ = [
    "VEHICLE_CLASS_MAP",
    "map_coco_class_id",
    "VehicleDetector",
    "TrackState",
    "VehicleTracker",
    "CrossingEvent",
    "VehicleCounter",
    "SpeedEstimator",
    "OverspeedAlert",
    "AlertManager",
]
