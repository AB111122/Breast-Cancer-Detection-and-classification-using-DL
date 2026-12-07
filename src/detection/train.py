from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from ultralytics import YOLO

from src.detection.dataset import load_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLO26 on a YOLO-format dataset.")
    parser.add_argument("--data", default="dataset.yaml", help="Path to the YOLO dataset YAML.")
    parser.add_argument("--model", default="yolo26m.pt", help="YOLO26 model or weights path.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0, cpu, or mps.")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="train")
    parser.add_argument("--weights-output", default="models/best.pt")
    parser.add_argument("--results-dir", default="results")
    return parser


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def train(args: argparse.Namespace) -> Path:
    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0:
        raise ValueError("epochs, imgsz, and batch must be positive integers.")
    dataset = load_dataset(args.data)
    split_counts = {split: dataset.image_count(split) for split in ("train", "val", "test")}

    model = YOLO(args.model)
    model.train(
        data=str(dataset.yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        plots=True,
    )

    trainer = getattr(model, "trainer", None)
    run_directory_value = getattr(trainer, "save_dir", None)
    completed_epoch = getattr(trainer, "epoch", None)
    if run_directory_value is None or not isinstance(completed_epoch, int) or completed_epoch < 0:
        raise RuntimeError("Ultralytics completed training without reporting its run directory and final epoch.")
    run_directory = Path(run_directory_value)
    best_weights = run_directory / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Ultralytics did not produce best weights at {best_weights}")

    weights_output = Path(args.weights_output).expanduser()
    weights_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, weights_output)

    results_directory = Path(args.results_dir)
    plot_source = run_directory / "results.png"
    plot_output = results_directory / "plots" / "results.png"
    if plot_source.is_file():
        plot_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plot_source, plot_output)
    else:
        print(f"Training plot was not generated at {plot_source}", file=sys.stderr)

    metadata: dict[str, object] = {
        "model_name": Path(args.model).stem,
        "model_path": str(weights_output.resolve()),
        "dataset_name": dataset.name,
        "dataset_yaml": str(dataset.yaml_path),
        "date": datetime.now(timezone.utc).isoformat(),
        "epochs": completed_epoch + 1,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "run_directory": str(run_directory.resolve()),
        "images": split_counts,
    }
    _write_json(results_directory / "training.json", metadata)
    print(f"Best YOLO26 weights saved to {weights_output}")
    return weights_output


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
