from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Dataset:
    yaml_path: Path
    root: Path
    name: str
    config: dict[str, Any]

    def image_count(self, split: str) -> int:
        source = self.config.get(split)
        if source is None:
            raise ValueError(f"Dataset YAML does not define the '{split}' split.")
        sources = source if isinstance(source, list) else [source]
        if not all(isinstance(item, str) for item in sources):
            raise ValueError(f"The '{split}' split must be a path or a list of paths.")

        count = 0
        for item in sources:
            path = Path(item)
            if not path.is_absolute():
                path = self.root / path
            if path.is_dir():
                count += sum(
                    1 for image_path in path.rglob("*")
                    if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
                )
            elif path.is_file() and path.suffix.lower() == ".txt":
                count += self._count_image_list(path)
            elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                count += 1
            else:
                raise FileNotFoundError(f"Dataset split path does not exist: {path}")
        return count

    @staticmethod
    def _count_image_list(list_path: Path) -> int:
        entries = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for entry in entries:
            image_path = Path(entry)
            if not image_path.is_absolute():
                image_path = (
                    list_path.parent / entry[2:]
                    if entry.startswith("./")
                    else Path.cwd() / image_path
                )
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                raise FileNotFoundError(f"Image listed in dataset split does not exist: {image_path}")
        return len(entries)


def load_dataset(path: str | Path) -> Dataset:
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML was not found: {yaml_path}")
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {yaml_path}")

    root_value = config.get("path", str(yaml_path.parent))
    if not isinstance(root_value, str):
        raise ValueError("Dataset YAML 'path' must be a string.")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    configured_name = config.get("name")
    name = configured_name.strip() if isinstance(configured_name, str) and configured_name.strip() else yaml_path.stem
    return Dataset(yaml_path, root, name, config)
