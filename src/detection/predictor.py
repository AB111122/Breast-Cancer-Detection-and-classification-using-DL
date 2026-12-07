from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.preprocessing import preprocess_image

DEFAULT_MODEL_PATH = "yolo26m.pt"


class ModelUnavailableError(RuntimeError):
    """Raised when YOLO weights cannot be loaded or downloaded."""


@dataclass(frozen=True)
class InferenceResult:
    detections: list[dict[str, Any]]
    annotated_image: np.ndarray
    inference_time_seconds: float


def _environment_float(name: str, default: str, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, default))
    except ValueError as exc:
        raise ValueError(f"{name} must be a number between {minimum} and {maximum}.") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _environment_bool(name: str, default: str = "false") -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be 'true' or 'false'.")
    return value == "true"


class Predictor:
    def __init__(self) -> None:
        self.model_path = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH).strip() or DEFAULT_MODEL_PATH
        self.using_default_weights = self.model_path == DEFAULT_MODEL_PATH
        self.conf_threshold = _environment_float("CONF_THRESHOLD", "0.25", 0.0, 1.0)
        self.iou_threshold = _environment_float("IOU_THRESHOLD", "0.7", 0.0, 1.0)
        try:
            self.imgsz = int(os.getenv("IMGSZ", "640"))
        except ValueError as exc:
            raise ValueError("IMGSZ must be a positive integer.") from exc
        if self.imgsz <= 0:
            raise ValueError("IMGSZ must be a positive integer.")
        self.preprocess_enabled = _environment_bool("PREPROCESS")
        self.model: YOLO | None = None

    def _load_model(self) -> YOLO:
        if self.model is not None:
            return self.model

        if not Path(self.model_path).is_file() and not self.using_default_weights:
            raise ModelUnavailableError(
                f"Model weights were not found at '{self.model_path}'. "
                "Set MODEL_PATH to an existing weights file."
            )
        try:
            self.model = YOLO(self.model_path)
        except Exception as exc:
            if self.using_default_weights:
                reason = (
                    "The pretrained yolo26m.pt weights are not available locally and "
                    "could not be downloaded. Check your internet connection and try again."
                )
            else:
                reason = f"The model weights at '{self.model_path}' could not be loaded."
            raise ModelUnavailableError(f"{reason} Details: {exc}") from exc
        return self.model

    @staticmethod
    def _class_name(names: Any, class_id: int) -> str:
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    def predict(
        self,
        image: np.ndarray,
        preprocess: bool | None = None,
        conf_threshold: float | None = None,
    ) -> InferenceResult:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Inference requires a decoded RGB image.")
        if image.dtype != np.uint8:
            raise ValueError("Inference requires an 8-bit RGB image.")
        if preprocess is not None and not isinstance(preprocess, bool):
            raise ValueError("preprocess must be true or false.")

        confidence = self.conf_threshold if conf_threshold is None else conf_threshold
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")

        original_height, original_width = image.shape[:2]
        preprocess_enabled = self.preprocess_enabled if preprocess is None else preprocess
        model_image = preprocess_image(image, self.imgsz) if preprocess_enabled else image
        model_image_bgr = np.ascontiguousarray(model_image[:, :, ::-1])

        model = self._load_model()
        started = time.perf_counter()
        results = model.predict(
            source=model_image_bgr,
            conf=float(confidence),
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )
        inference_time = time.perf_counter() - started
        if not results:
            raise RuntimeError("The model returned no inference result.")

        detections = self._convert_detections(
            results[0],
            original_width=original_width,
            original_height=original_height,
            model_width=model_image.shape[1],
            model_height=model_image.shape[0],
        )
        annotated = self._annotate(image, detections)
        return InferenceResult(detections, annotated, inference_time)

    def infer(self, image: np.ndarray, details: bool = True) -> tuple[np.ndarray, list[dict[str, Any]]] | np.ndarray:
        result = self.predict(image)
        if details:
            return result.annotated_image, result.detections
        return result.annotated_image

    def _convert_detections(
        self,
        result: Any,
        original_width: int,
        original_height: int,
        model_width: int,
        model_height: int,
    ) -> list[dict[str, Any]]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        x_scale = original_width / model_width
        y_scale = original_height / model_height
        detections: list[dict[str, Any]] = []
        for coordinates, confidence, class_value in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.cls.cpu().tolist(),
        ):
            class_id = int(class_value)
            x_min, y_min, x_max, y_max = (
                float(coordinates[0]) * x_scale,
                float(coordinates[1]) * y_scale,
                float(coordinates[2]) * x_scale,
                float(coordinates[3]) * y_scale,
            )
            box = {
                "x_min": max(0.0, min(x_min, float(original_width))),
                "y_min": max(0.0, min(y_min, float(original_height))),
                "x_max": max(0.0, min(x_max, float(original_width))),
                "y_max": max(0.0, min(y_max, float(original_height))),
            }
            score = float(confidence)
            detections.append(
                {
                    "box": box,
                    "class": class_id,
                    "score": score,
                    "category_id": class_id,
                    "class_name": self._class_name(result.names, class_id),
                    "confidence": score,
                }
            )
        return detections

    @staticmethod
    def _annotate(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        output = Image.fromarray(image.copy())
        draw = ImageDraw.Draw(output)
        line_width = max(1, int(min(output.width, output.height) * 0.005))
        font_size = max(12, int(min(output.width, output.height) * 0.03))
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

        for detection in detections:
            box = detection["box"]
            x_min, y_min = box["x_min"], box["y_min"]
            x_max, y_max = box["x_max"], box["y_max"]
            draw.rectangle((x_min, y_min, x_max, y_max), outline="red", width=line_width)
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            text_box = draw.textbbox((0, 0), label, font=font)
            text_height = text_box[3] - text_box[1]
            label_y = max(0, y_min - text_height - 4)
            draw.rectangle(
                (x_min, label_y, x_min + text_box[2] - text_box[0] + 6, label_y + text_height + 4),
                fill="red",
            )
            draw.text((x_min + 3, label_y + 2), label, fill="white", font=font)
        return np.asarray(output)
