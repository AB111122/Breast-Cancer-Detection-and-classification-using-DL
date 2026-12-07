#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.detection.predictor import (
    DEFAULT_MODEL_PATH,
    ModelUnavailableError,
    Predictor,
)

__all__ = ["DEFAULT_MODEL_PATH", "ModelUnavailableError", "Predictor"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Inference using YOLO26 weights")
    parser.add_argument("-i", "--image", required=True, help="Path to input image")
    parser.add_argument("-o", "--output", help="Output image path")
    args = parser.parse_args()

    with Image.open(args.image) as source_image:
        image = np.asarray(source_image.convert("RGB"))
    result = Predictor().predict(image)
    output_path = args.output or str(Path(args.image).with_stem(Path(args.image).stem + "_out"))
    Image.fromarray(result.annotated_image).save(output_path)
