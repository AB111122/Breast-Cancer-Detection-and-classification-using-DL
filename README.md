# AI-Assisted Breast Cancer Detection and Classification

Bahria University Final Year Project. This repository currently implements the **preprocessing and YOLO26m tumor-detection stages**, with a Flask web demo for inference and evaluation results. The model-performance page reads only metrics and plots created by the evaluation command; it does not invent placeholder scores.

> **Medical disclaimer:** Decision-support prototype, not a medical diagnosis. Do not use its output for clinical decisions.

## Pipeline status

| Stage | Status | Scope |
|---|---|---|
| Preprocessing | Active | Resize, min-max normalization, optional CLAHE |
| Tumor detection | Active | YOLO26m inference, training, validation and test evaluation |
| Tumor segmentation | Planned — `[FYP-LATER]` | U-Net placeholder only |
| Classification | Planned — `[FYP-LATER]` | DenseNet121 placeholder only |
| Explainability | Planned — `[FYP-LATER]` | Grad-CAM placeholder only |
| Reporting | Planned — `[FYP-LATER]` | Report-generation placeholder only |

The chatbot and optional legacy services are not part of the active demo. YOLO26 is retained; the active dependency is `ultralytics==8.4.227`.

## Quick start

Python 3.11 is the project runtime. Create a virtual environment and install the repository requirements from the project root.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.web
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.web
```

Open [http://127.0.0.1:33517](http://127.0.0.1:33517). The app can use a CPU; a compatible NVIDIA/PyTorch CUDA setup is optional for faster training and inference. Ultralytics may need internet access to download `yolo26m.pt` if it is not already present.

### Model weights and configuration

The default `yolo26m.pt` checkpoint is pretrained on COCO general-purpose images, **not breast-cancer-trained**. It is suitable only for checking the upload and inference flow. The UI displays a warning while those weights are active.

After training, `src.detection.train` saves the best checkpoint to `models/best.pt`. Configure the app from the repository root:

```powershell
$env:MODEL_PATH = "models\best.pt"
$env:CONF_THRESHOLD = "0.25"
$env:IOU_THRESHOLD = "0.7"
$env:IMGSZ = "640"
$env:PREPROCESS = "false"
python -m app.web
```

```bash
export MODEL_PATH="models/best.pt"
export CONF_THRESHOLD="0.25"
export IOU_THRESHOLD="0.7"
export IMGSZ="640"
export PREPROCESS="false"
python -m app.web
```

`MODEL_PATH` defaults to `yolo26m.pt`; `CONF_THRESHOLD` defaults to `0.25`, `IOU_THRESHOLD` to `0.7`, `IMGSZ` to `640`, and `PREPROCESS` to `false`. The Detect page lets each request override confidence and preprocessing. Preprocessing applies resize, min-max normalization, and CLAHE. Ultralytics handles non-maximum suppression.

## Dataset preparation

The converter expects the raw datasets arranged under `datasets/` as follows:

```text
datasets/
├── INbreast Release 1.0/
│   ├── AllXML/
│   ├── AllDICOMs/
│   └── INbreast.csv
├── CBIS-DDSM/
│   ├── csv/
│   └── jpeg/
└── all-mias/
    ├── Info.txt
    └── mdb*.pgm
```

The project’s converter supports [INbreast](https://www.kaggle.com/datasets/ramanathansp20/inbreast-dataset), [CBIS-DDSM](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset), and [MIAS](https://www.kaggle.com/datasets/kmader/mias-mammography). Obtain each dataset under its own terms and place its extracted files in the expected layout above before converting.

Run the converter from the repository root:

```powershell
python -m scripts.convert_dataset --mode yolo
```

```bash
python -m scripts.convert_dataset --mode yolo
```

The script asks whether to use `mass_low` and `mass_high` classes. Answer `n` for the default single class, `mass`; answer `y` for two classes, `mass_low` and `mass_high`. The converter’s source also supports `calcification` if its `chosen_classes` setting is changed, but that is not enabled by default. It randomly splits images into train/validation/test at 80/10/10 and enables offline augmentation in the script. The split is not seeded, so a fresh conversion may produce different membership. Do not regenerate splits between training and final evaluation.

The YOLO conversion creates `dataset.yaml` and the split folders and labels:

```text
dataset.yaml
train/images/   train/labels/
val/images/     val/labels/
test/images/    test/labels/
```

Generated datasets, labels and model weights are git-ignored. Check that `dataset.yaml` and all three image/label splits exist before training.

## Train and evaluate

Train YOLO26m (defaults: 100 epochs, 640px images, batch 16):

```powershell
python -m src.detection.train --data dataset.yaml --epochs 100 --imgsz 640 --batch 16 --device 0 --project runs/detect --name train
```

Use `--device cpu` when no CUDA GPU is available. The command writes Ultralytics run outputs under `runs/`, copies the best checkpoint to `models/best.pt`, and records training metadata in `results/training.json`.

Evaluate the saved checkpoint on **both** validation and test splits:

```powershell
python -m src.detection.evaluate --data dataset.yaml --model models/best.pt --device 0
```

Evaluation writes real precision, recall, F1, mAP@0.5, mAP@0.5:0.95, per-class AP, image counts, inference timing, model/dataset metadata and date to `results/metrics.json`. Available Ultralytics plots are copied to `results/plots/`. The web UI does not show performance values until that metrics file exists.

## Web pages

- **Detect** — single or multiple JPG/JPEG/PNG uploads, confidence slider, preprocessing toggle, loading state, original/annotated comparison, per-detection class/confidence/box table, count and inference time.
- **Model performance** — validation and test metric cards, per-class AP, model/dataset/split information, and available training/evaluation plots with click-to-enlarge. If no evaluated metrics exist, it shows an explicit empty state.
- **Pipeline / About** — current stages and clearly marked `[FYP-LATER]` placeholders, project information, and the medical disclaimer.

## API

With the app running:

```powershell
curl.exe http://127.0.0.1:33517/api/v1/health
curl.exe -sS -X POST -F "file=@demo\webapp.png" -F "conf_threshold=0.25" -F "preprocess=false" http://127.0.0.1:33517/api/v1/predict
curl.exe http://127.0.0.1:33517/api/v1/metrics
```

```bash
curl http://127.0.0.1:33517/api/v1/health
curl -sS -X POST -F "file=@demo/webapp.png" -F "conf_threshold=0.25" -F "preprocess=false" http://127.0.0.1:33517/api/v1/predict
curl http://127.0.0.1:33517/api/v1/metrics
```

`/api/v1/health` returns service status. `/api/v1/predict` returns original and annotated images as base64, detections, and inference time; repeat the `file` field to submit multiple images. Preprocessing and confidence are optional multipart form fields. `/api/v1/metrics` returns the contents of `results/metrics.json`; before evaluation it returns HTTP 404 with an explanatory JSON message. The existing `/api/v1/ground-truth` endpoint remains available for its prior annotation-visualization workflow.

`demo/webapp.png` is a UI/API smoke-test asset, not a mammogram or evaluation sample.

## Project structure

```text
app/                  Flask routes, templates, CSS and JavaScript
src/
  preprocessing/      Resize, normalization and CLAHE
  detection/          YOLO26 predictor, training, evaluation and dataset helpers
  segmentation/       [FYP-LATER] U-Net placeholder
  classification/     [FYP-LATER] DenseNet121 placeholder
  explainability/     [FYP-LATER] Grad-CAM placeholder
  reporting/          [FYP-LATER] report-generation placeholder
scripts/              Dataset conversion, augmentation, filters and visualization
legacy/               Preserved upstream tools not used by the active demo
models/               Git-ignored weights; put trained best.pt here
results/              Evaluation metrics and plots, generated by evaluate.py
docs/                 Project documentation and UI screenshots
tests/                Focused preprocessing, detection and web tests
```

## Screenshots

Screenshots are captured from the running UI:

| Page | Screenshot |
|---|---|
| Detect | [docs/screenshots/detect.png](docs/screenshots/detect.png) |
| Model performance | [docs/screenshots/performance.png](docs/screenshots/performance.png) |
| Pipeline / About | [docs/screenshots/pipeline.png](docs/screenshots/pipeline.png) |

The performance screenshot shows the real no-evaluation empty state when no `results/metrics.json` is available.

## Tests

Run the focused automated suite:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## Credits and license

This project is forked from [monajemi-arman/breast_cancer_detection](https://github.com/monajemi-arman/breast_cancer_detection). The upstream MIT `LICENSE` is retained; legacy modules are preserved under `legacy/`.

The upstream research is described in:

> Monajemi Mamaghani et al. (2026). “A novel hierarchical transfer learning to enhance breast cancer detection on screening mammography using deep learning.” *Physical and Engineering Sciences in Medicine*. [https://doi.org/10.1007/s13246-026-01781-9](https://doi.org/10.1007/s13246-026-01781-9)

The current YOLO26m detection stage is a separate FYP implementation and should not be confused with the pretrained COCO checkpoint or the paper’s reported results.
