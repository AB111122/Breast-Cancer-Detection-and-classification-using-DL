from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ultralytics import YOLO

from src.detection.dataset import Dataset, load_dataset

PLOT_NAMES = (
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "confusion_matrix.png",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate YOLO26 on the dataset val and test splits.")
    parser.add_argument("--data", default="dataset.yaml", help="Path to the YOLO dataset YAML.")
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", "models/best.pt"))
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/evaluate")
    parser.add_argument("--results-dir", default="results")
    return parser


def summarize_metrics(metrics: Any, image_count: int) -> dict[str, Any]:
    box_metrics = metrics.box
    precision = float(box_metrics.mp)
    recall = float(box_metrics.mr)
    class_f1 = box_metrics.f1
    f1 = float(class_f1.mean()) if len(class_f1) else 0.0
    names = metrics.names
    per_class_ap = []
    for metric_index, class_value in enumerate(box_metrics.ap_class_index):
        class_id = int(class_value)
        if isinstance(names, dict):
            class_name = str(names.get(class_id, class_id))
        elif isinstance(names, (list, tuple)) and class_id < len(names):
            class_name = str(names[class_id])
        else:
            class_name = str(class_id)
        class_precision, class_recall, ap50, ap5095 = box_metrics.class_result(metric_index)
        per_class_ap.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "precision": float(class_precision),
                "recall": float(class_recall),
                "ap50": float(ap50),
                "ap50_95": float(ap5095),
            }
        )

    speed = metrics.speed
    inference_time = speed.get("inference") if isinstance(speed, dict) else None
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": float(box_metrics.map50),
        "map50_95": float(box_metrics.map),
        "per_class_ap": per_class_ap,
        "images": image_count,
        "inference_time_ms_per_image": float(inference_time) if inference_time is not None else None,
    }


def _matching_training_metadata(results_dir: Path, model_path: Path) -> dict[str, Any] | None:
    metadata_path = results_dir / "training.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Training metadata must contain a JSON object: {metadata_path}")
    recorded_model = metadata.get("model_path")
    if not isinstance(recorded_model, str) or Path(recorded_model).resolve() != model_path.resolve():
        return None
    return metadata


def _copy_plots(run_directory: Path, plots_directory: Path, split: str) -> list[str]:
    destination = plots_directory / split
    copied: list[str] = []
    if not run_directory.is_dir():
        print(f"Ultralytics {split} output directory was not found: {run_directory}", file=sys.stderr)
        return copied

    for filename in PLOT_NAMES:
        source = run_directory / filename
        if source.is_file():
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination / filename)
            relative_path = (destination / filename).relative_to(plots_directory).as_posix()
            copied.append(relative_path)
            if split == "val":
                shutil.copy2(source, plots_directory / filename)

    for source in run_directory.glob("val_batch*_pred.jpg"):
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination / source.name)
        copied.append((destination / source.name).relative_to(plots_directory).as_posix())
    return copied


def evaluate(args: argparse.Namespace) -> Path:
    if args.batch <= 0 or (args.imgsz is not None and args.imgsz <= 0):
        raise ValueError("batch and imgsz must be positive integers.")
    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights were not found: {model_path}")
    dataset: Dataset = load_dataset(args.data)
    image_counts = {split: dataset.image_count(split) for split in ("train", "val", "test")}
    results_directory = Path(args.results_dir)
    plots_directory = results_directory / "plots"
    training_metadata = _matching_training_metadata(results_directory, model_path)
    image_size = args.imgsz or (training_metadata.get("imgsz") if training_metadata else None) or 640

    model = YOLO(str(model_path))
    split_metrics: dict[str, dict[str, Any]] = {}
    split_plots: dict[str, list[str]] = {}
    project_directory = Path(args.project).expanduser().resolve()
    for split in ("val", "test"):
        metrics = model.val(
            data=str(dataset.yaml_path),
            split=split,
            imgsz=image_size,
            batch=args.batch,
            device=args.device,
            project=str(project_directory),
            name=split,
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        split_metrics[split] = summarize_metrics(metrics, image_counts[split])
        split_plots[split] = _copy_plots(project_directory / split, plots_directory, split)

    if training_metadata:
        training_plot = Path(str(training_metadata.get("run_directory", ""))) / "results.png"
        if training_plot.is_file():
            plots_directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(training_plot, plots_directory / "results.png")
    if not (plots_directory / "results.png").is_file():
        print("Training curve results.png is unavailable for the selected weights.", file=sys.stderr)

    recorded_model_name = training_metadata.get("model_name") if training_metadata else None
    model_name = recorded_model_name if isinstance(recorded_model_name, str) and recorded_model_name else model_path.stem
    report: dict[str, Any] = {
        "model_name": model_name,
        "model_path": str(model_path.resolve()),
        "dataset_name": dataset.name,
        "dataset_yaml": str(dataset.yaml_path),
        "date": datetime.now(timezone.utc).isoformat(),
        "epochs": training_metadata.get("epochs") if training_metadata else None,
        "imgsz": image_size,
        "images": image_counts,
        "splits": split_metrics,
        "plots": {
            "training_curves": "plots/results.png" if (plots_directory / "results.png").is_file() else None,
            "val": split_plots["val"],
            "test": split_plots["test"],
        },
    }
    metrics_path = results_directory / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = metrics_path.with_suffix(metrics_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(metrics_path)
    print(f"Evaluation metrics saved to {metrics_path}")
    return metrics_path


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    evaluate(args)


if __name__ == "__main__":
    main()
