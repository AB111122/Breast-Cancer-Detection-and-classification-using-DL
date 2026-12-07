# Detection

Active YOLO26m inference, training, and evaluation.

```powershell
python -m src.detection.train --data dataset.yaml --epochs 100 --imgsz 640 --batch 16 --device 0 --project runs/detect --name train
python -m src.detection.evaluate --data dataset.yaml --model models/best.pt
```

`predictor.py` reads `MODEL_PATH`, `CONF_THRESHOLD`, `IOU_THRESHOLD`, and `IMGSZ`. Preprocessing is disabled by default; set `PREPROCESS=true` to enable it, or pass the per-request flag to `Predictor.predict`.

Evaluation writes real validation/test measurements to `results/metrics.json` and copies available Ultralytics plots under `results/plots/`. Training records its run metadata in `results/training.json`.
