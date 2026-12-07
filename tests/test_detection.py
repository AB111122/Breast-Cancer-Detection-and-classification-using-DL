import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.detection.dataset import load_dataset
from src.detection.evaluate import evaluate, summarize_metrics
from src.detection.predictor import Predictor
from src.preprocessing import normalize, preprocess_image
from src.detection.train import train


def fake_class_result(index):
    if index != 0:
        raise IndexError(index)
    return 0.8, 0.6, 0.7, 0.4


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self, coordinates):
        self.xyxy = FakeTensor(coordinates)
        self.conf = FakeTensor([0.9])
        self.cls = FakeTensor([0])

    def __len__(self):
        return len(self.xyxy.values)


class FakeModel:
    def __init__(self, coordinates):
        self.result = SimpleNamespace(boxes=FakeBoxes(coordinates), names={0: "mass"})
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


class PreprocessingTests(unittest.TestCase):
    def test_constant_image_normalizes_to_zero_without_dividing_by_zero(self):
        image = np.full((12, 16, 3), 127, dtype=np.uint8)
        normalized = normalize(image)
        self.assertEqual(normalized.dtype, np.uint8)
        self.assertTrue(np.all(normalized == 0))

    def test_preprocess_resizes_and_keeps_rgb_channels(self):
        image = np.full((20, 40, 3), 90, dtype=np.uint8)
        processed = preprocess_image(image, size=32)
        self.assertEqual(processed.shape, (32, 32, 3))
        self.assertEqual(processed.dtype, np.uint8)


class PredictorTests(unittest.TestCase):
    def test_loads_once_and_passes_thresholds_to_ultralytics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            weights = Path(temporary_directory) / "best.pt"
            weights.touch()
            fake_model = FakeModel([[10, 20, 110, 120]])
            environment = {
                "MODEL_PATH": str(weights),
                "CONF_THRESHOLD": "0.25",
                "IOU_THRESHOLD": "0.6",
                "IMGSZ": "640",
                "PREPROCESS": "false",
            }
            with patch.dict(os.environ, environment), patch(
                "src.detection.predictor.YOLO", return_value=fake_model
            ) as model_factory:
                predictor = Predictor()
                first = predictor.predict(np.zeros((200, 300, 3), dtype=np.uint8), conf_threshold=0.4)
                second = predictor.predict(np.zeros((200, 300, 3), dtype=np.uint8))

            model_factory.assert_called_once_with(str(weights))
            self.assertEqual(len(fake_model.calls), 2)
            self.assertEqual(fake_model.calls[0]["conf"], 0.4)
            self.assertEqual(fake_model.calls[0]["iou"], 0.6)
            self.assertEqual(fake_model.calls[0]["imgsz"], 640)
            self.assertEqual(first.detections[0]["class_name"], "mass")
            self.assertEqual(first.detections[0]["box"]["x_min"], 10.0)
            self.assertEqual(first.annotated_image.shape, (200, 300, 3))
            self.assertEqual(second.detections[0]["confidence"], 0.9)

    def test_preprocessed_boxes_are_mapped_back_to_original_image(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            weights = Path(temporary_directory) / "best.pt"
            weights.touch()
            fake_model = FakeModel([[64, 128, 320, 512]])
            environment = {
                "MODEL_PATH": str(weights),
                "PREPROCESS": "false",
                "IMGSZ": "640",
            }
            with patch.dict(os.environ, environment), patch(
                "src.detection.predictor.YOLO", return_value=fake_model
            ):
                result = Predictor().predict(np.zeros((50, 100, 3), dtype=np.uint8), preprocess=True)

            self.assertEqual(result.detections[0]["box"], {
                "x_min": 10.0,
                "y_min": 10.0,
                "x_max": 50.0,
                "y_max": 40.0,
            })


class EvaluationTests(unittest.TestCase):
    def test_summary_uses_ultralytics_class_f1_and_real_metric_fields(self):
        box_metrics = SimpleNamespace(
            mp=0.8,
            mr=0.6,
            f1=np.array([0.75]),
            map50=0.7,
            map=0.4,
            ap_class_index=[0],
            class_result=fake_class_result,
        )
        metrics = SimpleNamespace(
            box=box_metrics,
            names={0: "mass"},
            speed={"inference": 3.25},
        )

        summary = summarize_metrics(metrics, image_count=7)

        self.assertEqual(summary["f1"], 0.75)
        self.assertEqual(summary["map50"], 0.7)
        self.assertEqual(summary["map50_95"], 0.4)
        self.assertEqual(summary["images"], 7)
        self.assertEqual(summary["inference_time_ms_per_image"], 3.25)
        self.assertEqual(summary["per_class_ap"][0]["class_name"], "mass")
        self.assertEqual(summary["per_class_ap"][0]["ap50_95"], 0.4)

    def test_summary_reports_zero_f1_when_no_class_scores_exist(self):
        metrics = SimpleNamespace(
            box=SimpleNamespace(
                mp=0.0,
                mr=0.0,
                f1=np.array([]),
                map50=0.0,
                map=0.0,
                ap_class_index=[],
                class_result=fake_class_result,
            ),
            names={},
            speed={},
        )

        self.assertEqual(summarize_metrics(metrics, image_count=0)["f1"], 0.0)

    def test_dataset_split_image_counts_ignore_non_image_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_images = root / "train" / "images"
            train_images.mkdir(parents=True)
            (train_images / "one.jpg").touch()
            (train_images / "two.PNG").touch()
            (train_images / "labels.txt").touch()
            for split in ("val", "test"):
                image_directory = root / split / "images"
                image_directory.mkdir(parents=True)
                (image_directory / f"{split}.jpg").touch()
            dataset_yaml = root / "dataset.yaml"
            dataset_yaml.write_text(
                "path: .\ntrain: train/images\nval: val/images\ntest: test/images\nnames: [mass]\n",
                encoding="utf-8",
            )

            dataset = load_dataset(dataset_yaml)

            self.assertEqual(dataset.name, "dataset")
            self.assertEqual(dataset.image_count("train"), 2)
            self.assertEqual(dataset.image_count("val"), 1)
            self.assertEqual(dataset.image_count("test"), 1)

    def test_evaluate_writes_validation_and_test_metrics_and_plots(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for split in ("train", "val", "test"):
                image_directory = root / split / "images"
                image_directory.mkdir(parents=True)
                (image_directory / f"{split}.jpg").touch()
            dataset_yaml = root / "dataset.yaml"
            dataset_yaml.write_text(
                "path: .\nname: mammography\ntrain: train/images\nval: val/images\ntest: test/images\nnames: [mass]\n",
                encoding="utf-8",
            )
            weights = root / "best.pt"
            weights.touch()
            results_directory = root / "results"
            training_run = root / "runs" / "train"
            training_run.mkdir(parents=True)
            (training_run / "results.png").write_bytes(b"training curves")
            (results_directory).mkdir()
            (results_directory / "training.json").write_text(
                json.dumps({
                    "model_path": str(weights.resolve()),
                    "run_directory": str(training_run),
                    "epochs": 4,
                    "imgsz": 384,
                }),
                encoding="utf-8",
            )

            class ValidationModel:
                def __init__(self):
                    self.splits = []

                def val(self, **kwargs):
                    split = kwargs["split"]
                    self.splits.append(split)
                    run_directory = Path(kwargs["project"]) / kwargs["name"]
                    run_directory.mkdir(parents=True, exist_ok=True)
                    for filename in (
                        "PR_curve.png",
                        "F1_curve.png",
                        "P_curve.png",
                        "R_curve.png",
                        "confusion_matrix.png",
                        "val_batch0_pred.jpg",
                    ):
                        (run_directory / filename).write_bytes(filename.encode())
                    return SimpleNamespace(
                        box=SimpleNamespace(
                            mp=0.8,
                            mr=0.6,
                            f1=np.array([0.75]),
                            map50=0.7,
                            map=0.4,
                            ap_class_index=[0],
                            class_result=fake_class_result,
                        ),
                        names={0: "mass"},
                        speed={"inference": 3.25},
                    )

            fake_model = ValidationModel()
            args = argparse.Namespace(
                data=str(dataset_yaml),
                model=str(weights),
                imgsz=None,
                batch=8,
                device="cpu",
                project=str(root / "runs" / "evaluate"),
                results_dir=str(results_directory),
            )
            with patch("src.detection.evaluate.YOLO", return_value=fake_model):
                metrics_path = evaluate(args)

            report = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(fake_model.splits, ["val", "test"])
            self.assertEqual(report["dataset_name"], "mammography")
            self.assertEqual(report["epochs"], 4)
            self.assertEqual(report["imgsz"], 384)
            self.assertEqual(report["images"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(report["splits"]["val"]["map50"], 0.7)
            self.assertEqual(report["splits"]["test"]["inference_time_ms_per_image"], 3.25)
            self.assertTrue((results_directory / "plots" / "results.png").is_file())
            self.assertTrue((results_directory / "plots" / "PR_curve.png").is_file())
            self.assertTrue((results_directory / "plots" / "test" / "PR_curve.png").is_file())
            self.assertTrue((results_directory / "plots" / "val" / "val_batch0_pred.jpg").is_file())


class TrainingTests(unittest.TestCase):
    def test_training_copies_best_weights_and_records_run_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for split in ("train", "val", "test"):
                image_directory = root / split / "images"
                image_directory.mkdir(parents=True)
                (image_directory / f"{split}.jpg").touch()
            dataset_yaml = root / "dataset.yaml"
            dataset_yaml.write_text(
                "path: .\ntrain: train/images\nval: val/images\ntest: test/images\nnames: [mass]\n",
                encoding="utf-8",
            )
            run_directory = root / "runs" / "detect" / "run1"

            class TrainingModel:
                trainer = SimpleNamespace(save_dir=run_directory, epoch=2)

                def train(self, **kwargs):
                    self.called_with = kwargs
                    best_weights = run_directory / "weights" / "best.pt"
                    best_weights.parent.mkdir(parents=True)
                    best_weights.write_bytes(b"trained weights")
                    run_directory.mkdir(parents=True, exist_ok=True)
                    (run_directory / "results.png").write_bytes(b"training curves")

            args = argparse.Namespace(
                data=str(dataset_yaml),
                model="yolo26m.pt",
                epochs=10,
                imgsz=640,
                batch=4,
                device="cpu",
                project=str(root / "runs" / "detect"),
                name="run1",
                weights_output=str(root / "models" / "best.pt"),
                results_dir=str(root / "results"),
            )
            with patch("src.detection.train.YOLO", return_value=TrainingModel()):
                weights_path = train(args)

            metadata = json.loads((root / "results" / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(weights_path.read_bytes(), b"trained weights")
            self.assertEqual(metadata["epochs"], 3)
            self.assertEqual(metadata["epochs_requested"], 10)
            self.assertEqual(metadata["images"], {"train": 1, "val": 1, "test": 1})
            self.assertTrue((root / "results" / "plots" / "results.png").is_file())


if __name__ == "__main__":
    unittest.main()
