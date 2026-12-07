#!/usr/bin/env python3
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


DEFAULT_MODEL_PATH = "yolo26m.pt"
MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH).strip() or DEFAULT_MODEL_PATH


class ModelUnavailableError(RuntimeError):
    """Raised when YOLO weights cannot be loaded or downloaded."""


class Predictor:
    def __init__(self):
        try:
            self.conf_threshold = float(os.getenv("CONF_THRESHOLD", "0.25"))
        except ValueError as exc:
            raise ValueError("CONF_THRESHOLD must be a number between 0 and 1.") from exc

        if not 0 <= self.conf_threshold <= 1:
            raise ValueError("CONF_THRESHOLD must be between 0 and 1.")

        self.model_path = MODEL_PATH
        self.using_default_weights = self.model_path == DEFAULT_MODEL_PATH
        self.model = None

    def _load_model(self):
        if self.model is not None:
            return self.model

        configured_path = Path(self.model_path)
        if not configured_path.is_file() and self.model_path != DEFAULT_MODEL_PATH:
            raise ModelUnavailableError(
                f"Model weights were not found at '{self.model_path}'. "
                "Set MODEL_PATH to an existing weights file."
            )

        try:
            self.model = YOLO(self.model_path)
        except Exception as exc:
            if self.model_path == DEFAULT_MODEL_PATH:
                reason = (
                    "The pretrained yolo26m.pt weights are not available locally and "
                    "could not be downloaded. Check your internet connection and try again."
                )
            else:
                reason = f"The model weights at '{self.model_path}' could not be loaded."
            raise ModelUnavailableError(f"{reason} Details: {exc}") from exc

        return self.model

    @staticmethod
    def _class_name(names, class_id):
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    def infer(self, image, details=True):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Inference requires a decoded RGB image.")

        model = self._load_model()
        image_bgr = np.ascontiguousarray(image[:, :, ::-1])
        results = model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            verbose=False,
        )
        if not results:
            raise RuntimeError("The model returned no inference result.")

        result = results[0]
        predictions = self.convert_predictions_to_json(result)
        image_with_overlay = self.overlay_predictions(image, predictions)
        if details:
            return image_with_overlay, predictions
        return image_with_overlay

    @staticmethod
    def overlay_predictions(image, predictions):
        output = Image.fromarray(image.copy())
        draw = ImageDraw.Draw(output)
        line_width = max(1, int(min(output.width, output.height) * 0.005))
        font_size = max(12, int(min(output.width, output.height) * 0.03))
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

        for prediction in predictions:
            box = prediction["box"]
            x1, y1 = box["x_min"], box["y_min"]
            x2, y2 = box["x_max"], box["y_max"]
            draw.rectangle((x1, y1, x2, y2), outline="red", width=line_width)

            label = f"{prediction['class_name']} {prediction['confidence']:.2f}"
            text_box = draw.textbbox((0, 0), label, font=font)
            text_height = text_box[3] - text_box[1]
            label_y = max(0, y1 - text_height - 4)
            draw.rectangle(
                (x1, label_y, x1 + text_box[2] - text_box[0] + 6, label_y + text_height + 4),
                fill="red",
            )
            draw.text((x1 + 3, label_y + 2), label, fill="white", font=font)

        return np.asarray(output)

    def convert_predictions_to_json(self, result):
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        classes = boxes.cls.cpu().tolist()
        output = []

        for coordinates, confidence, class_value in zip(xyxy, confidences, classes):
            class_id = int(class_value)
            class_name = self._class_name(result.names, class_id)
            x_min, y_min, x_max, y_max = (float(value) for value in coordinates)
            output.append(
                {
                    "box": {
                        "x_min": x_min,
                        "y_min": y_min,
                        "x_max": x_max,
                        "y_max": y_max,
                    },
                    "class": class_id,
                    "score": float(confidence),
                    "category_id": class_id,
                    "class_name": class_name,
                    "confidence": float(confidence),
                }
            )

        return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Inference using YOLO26 weights")
    parser.add_argument("-i", "--image", required=True, help="Path to input image")
    parser.add_argument("-o", "--output", help="Output image path")
    args = parser.parse_args()

    with Image.open(args.image) as source_image:
        image = np.asarray(source_image.convert("RGB"))
    predictor = Predictor()
    output_image, _ = predictor.infer(image)
    output_path = args.output or str(Path(args.image).with_stem(Path(args.image).stem + "_out"))
    Image.fromarray(output_image).save(output_path)
