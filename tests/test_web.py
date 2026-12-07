import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from app import web
from src.detection.predictor import InferenceResult


def image_upload():
    buffer = io.BytesIO()
    Image.new("RGB", (20, 12), color=(90, 90, 90)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def fake_predictor():
    detection = {
        "class_name": "mass",
        "confidence": 0.91,
        "box": {"x_min": 1.0, "y_min": 2.0, "x_max": 8.0, "y_max": 9.0},
    }
    return SimpleNamespace(
        using_default_weights=False,
        preprocess_enabled=False,
        conf_threshold=0.25,
        predict=Mock(
            return_value=InferenceResult(
                detections=[detection],
                annotated_image=np.zeros((12, 20, 3), dtype=np.uint8),
                inference_time_seconds=0.012,
            )
        ),
    )


class WebUiTests(unittest.TestCase):
    def setUp(self):
        web.app.config.update(TESTING=True)
        self.client = web.app.test_client()

    def test_detect_page_shows_results_and_passes_controls_to_predictor(self):
        predictor = fake_predictor()
        with patch.object(web, "predictor", predictor):
            response = self.client.post(
                "/",
                data={
                    "file": (image_upload(), "scan.png"),
                    "confidence": "0.61",
                    "preprocess": "true",
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Detection results", response.data)
        self.assertIn(b"mass", response.data)
        self.assertIn(b"0.012 s", response.data)
        self.assertIn(b"X min", response.data)
        predictor.predict.assert_called_once()
        self.assertTrue(predictor.predict.call_args.kwargs["preprocess"])
        self.assertEqual(predictor.predict.call_args.kwargs["conf_threshold"], 0.61)

    def test_prediction_api_preserves_response_and_accepts_preprocessing_override(self):
        predictor = fake_predictor()
        with patch.object(web, "predictor", predictor):
            response = self.client.post(
                "/api/v1/predict",
                data={
                    "file": (image_upload(), "scan.png"),
                    "preprocess": "true",
                    "conf_threshold": "0.45",
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["data"]["predictions"][0]["class_name"], "mass")
        self.assertEqual(payload["data"]["inference_time_seconds"], 0.012)
        self.assertTrue(predictor.predict.call_args.kwargs["preprocess"])
        self.assertEqual(predictor.predict.call_args.kwargs["conf_threshold"], 0.45)

    def test_metrics_api_returns_real_file_or_explicit_empty_error(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_directory = Path(temporary_directory)
            metrics_path = results_directory / "metrics.json"
            with patch.object(web, "RESULTS_DIRECTORY", results_directory):
                missing = self.client.get("/api/v1/metrics")
                metrics_path.write_text(json.dumps({"splits": {"val": {"f1": 0.73}}}), encoding="utf-8")
                available = self.client.get("/api/v1/metrics")

        self.assertEqual(missing.status_code, 404)
        self.assertIn("No evaluation metrics", missing.get_json()["message"])
        self.assertEqual(available.status_code, 200)
        self.assertEqual(available.get_json()["splits"]["val"]["f1"], 0.73)

    def test_performance_page_shows_no_metrics_empty_state(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_directory = Path(temporary_directory)
            with patch.object(web, "RESULTS_DIRECTORY", results_directory), patch.object(
                web, "PLOTS_DIRECTORY", results_directory / "plots"
            ):
                response = self.client.get("/performance")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No trained model evaluated yet", response.data)
        self.assertIn(b"python -m src.detection.evaluate", response.data)
        self.assertNotIn(b"0.000", response.data)

    def test_performance_page_renders_metrics_and_existing_plots(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_directory = Path(temporary_directory)
            plots_directory = results_directory / "plots"
            plots_directory.mkdir()
            (results_directory / "metrics.json").write_text(
                json.dumps({
                    "model_name": "yolo26m",
                    "dataset_name": "mammography",
                    "epochs": 20,
                    "imgsz": 640,
                    "date": "2026-01-01",
                    "images": {"train": 30, "val": 8, "test": 8},
                    "splits": {
                        "val": {
                            "images": 8,
                            "precision": 0.81,
                            "recall": 0.72,
                            "f1": 0.76,
                            "map50": 0.84,
                            "map50_95": 0.61,
                            "inference_time_ms_per_image": 2.4,
                            "per_class_ap": [{
                                "class_id": 0,
                                "class_name": "mass",
                                "precision": 0.81,
                                "recall": 0.72,
                                "ap50": 0.84,
                                "ap50_95": 0.61,
                            }],
                        },
                        "test": {
                            "images": 8,
                            "precision": 0.79,
                            "recall": 0.7,
                            "f1": 0.74,
                            "map50": 0.82,
                            "map50_95": 0.59,
                            "inference_time_ms_per_image": 2.5,
                            "per_class_ap": [],
                        },
                    },
                }),
                encoding="utf-8",
            )
            for filename in ("results.png", "PR_curve.png", "F1_curve.png", "confusion_matrix.png"):
                (plots_directory / filename).write_bytes(b"plot")

            with patch.object(web, "RESULTS_DIRECTORY", results_directory), patch.object(
                web, "PLOTS_DIRECTORY", plots_directory
            ):
                response = self.client.get("/performance")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"mammography", response.data)
        self.assertIn(b"0.810", response.data)
        self.assertIn(b"Per-class average precision", response.data)
        self.assertIn(b"PR curve", response.data)
        self.assertIn(b"/results/plots/PR_curve.png", response.data)

    def test_pipeline_page_marks_future_stages_as_planned(self):
        response = self.client.get("/pipeline")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Decision-support prototype, not a medical diagnosis.", response.data)
        self.assertIn(b"Planned", response.data)
        self.assertIn(b"DenseNet121", response.data)


if __name__ == "__main__":
    unittest.main()
