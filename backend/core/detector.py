"""YOLOv8 vehicle detection module with CUDA acceleration and safe CPU fallback."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from backend.utils.gpu_utils import clear_cuda_cache, resolve_device
from config.settings import MODELS_DIR, Point2D

logger = logging.getLogger(__name__)

# COCO class IDs corresponding to road vehicles
VEHICLE_CLASS_MAP: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

TARGET_COCO_IDS: list[int] = sorted(VEHICLE_CLASS_MAP.keys())


def map_coco_class_id(class_id: int) -> str | None:
    """Map a COCO class ID to a canonical vehicle category or None if unsupported."""
    return VEHICLE_CLASS_MAP.get(int(class_id))


@dataclass(slots=True)
class DetectionOutput:
    """Structured vehicle detections for downstream tracking."""

    detections: sv.Detections
    vehicle_types: list[str]
    inference_ms: float


class ModelLoadError(RuntimeError):
    """Raised when YOLO weights fail to load."""


class VehicleDetector:
    """Wraps Ultralytics YOLO inference for cars, motorcycles, buses, and trucks."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        device: str = "auto",
        use_half: bool = True,
        imgsz: int = 640,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.use_half = use_half
        self.imgsz = imgsz
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        self.active_device, self.device_status = resolve_device(device)
        self.model = None
        self._load_model()

    def _resolve_model_path(self, model_name: str) -> Path:
        candidate = Path(model_name)
        if candidate.is_file():
            return candidate
        in_models = MODELS_DIR / candidate.name
        if in_models.is_file():
            return in_models
        return in_models

    def _load_model(self) -> None:
        """Load YOLO model weights into memory and warm up on target device."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError("ultralytics package is not installed.") from exc

        model_path = self._resolve_model_path(self.model_name)
        load_target = str(model_path if model_path.exists() else Path(self.model_name).name)

        try:
            logger.info("Loading YOLO model '%s' on device '%s'...", load_target, self.active_device)
            model = YOLO(load_target)
            model.to(self.active_device)

            # Copy downloaded weights into models/ directory if Ultralytics placed them in cwd
            cwd_weight = Path(Path(self.model_name).name)
            if cwd_weight.exists() and not model_path.exists() and cwd_weight.resolve() != model_path.resolve():
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                shutil.move(str(cwd_weight), str(model_path))
                model = YOLO(str(model_path))
                model.to(self.active_device)

            self.model = model
            logger.info("YOLO model '%s' ready (%s).", self.model_name, self.device_status)
        except Exception as exc:
            if self.active_device == "cuda":
                logger.warning("Failed loading model on CUDA (%s); retrying on CPU.", exc)
                clear_cuda_cache()
                self.active_device = "cpu"
                self.device_status = "CPU fallback after CUDA model load failure"
                try:
                    model = YOLO(load_target)
                    model.to("cpu")
                    self.model = model
                    return
                except Exception as cpu_exc:
                    raise ModelLoadError(f"Failed loading YOLO model on CPU fallback: {cpu_exc}") from cpu_exc
            raise ModelLoadError(f"Failed loading YOLO model '{self.model_name}': {exc}") from exc

    def reload_config(
        self,
        model_name: str | None = None,
        device: str | None = None,
        use_half: bool | None = None,
        imgsz: int | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> None:
        """Update detector hyperparameters and reload weights if model/device changed."""
        need_reload = False
        if model_name and model_name != self.model_name:
            self.model_name = model_name
            need_reload = True
        if device and device != self.requested_device:
            self.requested_device = device
            self.active_device, self.device_status = resolve_device(device)
            need_reload = True
        if use_half is not None:
            self.use_half = use_half
        if imgsz is not None:
            self.imgsz = imgsz
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold
        if iou_threshold is not None:
            self.iou_threshold = iou_threshold

        if need_reload:
            clear_cuda_cache()
            self._load_model()

    def detect(
        self,
        frame: np.ndarray,
        roi_enabled: bool = False,
        roi_polygon: list[Point2D] | None = None,
    ) -> DetectionOutput:
        """Run vehicle detection on a single BGR frame."""
        if self.model is None:
            raise ModelLoadError("Detector model is not initialized.")

        try:
            results = self.model.predict(
                source=frame,
                imgsz=self.imgsz,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                classes=TARGET_COCO_IDS,
                device=self.active_device,
                verbose=False,
            )
        except RuntimeError as exc:
            # Handle CUDA OOM gracefully by shrinking imgsz or falling back to CPU
            if "out of memory" in str(exc).lower() and self.active_device == "cuda":
                logger.warning("CUDA OOM during inference; clearing cache and falling back to CPU.")
                clear_cuda_cache()
                self.active_device = "cpu"
                self.device_status = "CPU fallback after CUDA OOM"
                self.model.to("cpu")
                results = self.model.predict(
                    source=frame,
                    imgsz=min(self.imgsz, 640),
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    classes=TARGET_COCO_IDS,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise

        res = results[0]
        inference_ms = float(sum(res.speed.values())) if hasattr(res, "speed") and res.speed else 0.0
        detections = sv.Detections.from_ultralytics(res)

        if len(detections) == 0:
            return DetectionOutput(detections=sv.Detections.empty(), vehicle_types=[], inference_ms=inference_ms)

        # Keep only mapped vehicle classes and optionally filter by ROI polygon
        h, w = frame.shape[:2]
        roi_contour = None
        if roi_enabled and roi_polygon and len(roi_polygon) >= 3:
            roi_contour = np.array(
                [[int(pt.x * w), int(pt.y * h)] for pt in roi_polygon],
                dtype=np.int32,
            )

        keep_indices: list[int] = []
        vehicle_types: list[str] = []
        class_ids = detections.class_id if detections.class_id is not None else []
        for idx, cid in enumerate(class_ids):
            vtype = map_coco_class_id(int(cid))
            if vtype is None:
                continue
            if roi_contour is not None:
                x1, y1, x2, y2 = detections.xyxy[idx]
                anchor = (float((x1 + x2) / 2.0), float(y2))
                if cv2.pointPolygonTest(roi_contour, anchor, False) < 0:
                    continue
            keep_indices.append(idx)
            vehicle_types.append(vtype)

        if not keep_indices:
            return DetectionOutput(detections=sv.Detections.empty(), vehicle_types=[], inference_ms=inference_ms)

        filtered = detections[keep_indices]
        return DetectionOutput(detections=filtered, vehicle_types=vehicle_types, inference_ms=inference_ms)
