import base64
import io
import json
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from app.infer import ModelUnavailableError, Predictor
from waitress import serve

# Host and port for waitress server
host = '0.0.0.0'
port = 33517

app = Flask(__name__)

# Enable CORS and allow all hosts
CORS(app, resources={r"/*": {"origins": "*"}})

# Allowed file extensions
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIRECTORY = PROJECT_ROOT / 'results'
PLOTS_DIRECTORY = RESULTS_DIRECTORY / 'plots'

predictor = Predictor()

if predictor.using_default_weights:
    app.logger.warning(
        "Using pretrained yolo26m.pt weights; these are not breast-cancer-trained. "
        "TODO: set MODEL_PATH to fine-tuned breast-cancer weights."
    )


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded as an image."""


def api_error_response(error, prefix=""):
    message = f"{prefix}{error}" if prefix else str(error)
    if isinstance(error, InvalidImageError):
        status_code = 400
    elif isinstance(error, ModelUnavailableError):
        status_code = 503
    else:
        status_code = 500
    return jsonify({"status": "error", "message": message}), status_code


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def draw_boxes(image, annotations):
    draw = ImageDraw.Draw(image)
    line_width = max(1, int(min(image.width, image.height) * 0.005))

    font_size = int(min(image.width, image.height) * 0.03)  # 3% of smaller dimension
    font = None

    try_fonts = ["arial.ttf", "DejaVuSans.ttf", "LiberationSans.ttf"]
    for font_name in try_fonts:
        try:
            font = ImageFont.truetype(font_name, font_size)
            break
        except IOError:
            continue

    if font is None:
        font = ImageFont.load_default()
        print("Warning: Using non-scalable default font. For better results, install a TTF font.")

    for ann in annotations:
        x, y, width, height = ann['bbox']

        draw.rectangle([x, y, x + width, y + height], outline="red", width=line_width)

        label = str(int(ann['category_id']))

        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        text_x = x
        text_y = y - text_height - 2  # 2px padding
        if text_y < 0:
            text_y = y  # Move inside if at top edge

        # Draw label background
        draw.rectangle(
            [text_x, text_y, text_x + text_width, text_y + text_height],
            fill="red"
        )

        # Draw label text
        draw.text((text_x, text_y), label, fill="white", font=font)

    return image


def process_image(
    file,
    gt_file=None,
    gt_json=None,
    infer_model=True,
    preprocess=None,
    conf_threshold=None,
):
    try:
        file.stream.seek(0)
        with Image.open(file.stream) as source_image:
            source_image.load()
            img = source_image.convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "This upload could not be decoded as an image. Please upload a valid JPG, JPEG, or PNG file."
        ) from exc

    output = io.BytesIO()
    img.save(output, format='JPEG')
    image_data_orig = base64.b64encode(output.getvalue()).decode('utf-8')

    annotations = []
    gt_data = None
    if gt_json is not None:
        image_id = None
        for image in gt_json['images']:
            if image['file_name'] == file.filename:
                image_id = image['id']
                break
        if image_id is not None:
            annotations = [ann for ann in gt_json['annotations'] if ann['image_id'] == image_id]
    elif gt_file and gt_file.filename.endswith('.json'):
        gt_json_local = json.load(gt_file)
        image_id = None
        for image in gt_json_local['images']:
            if image['file_name'] == file.filename:
                image_id = image['id']
                break
        if image_id is not None:
            annotations = [ann for ann in gt_json_local['annotations'] if ann['image_id'] == image_id]

    if annotations:
        img_gt = draw_boxes(img.copy(), annotations)
        gt_output = io.BytesIO()
        img_gt.save(gt_output, format='JPEG')
        gt_data = base64.b64encode(gt_output.getvalue()).decode('utf-8')

    inferred_data = None
    predictions = []
    inference_time_seconds = None
    if infer_model:
        image_array = np.array(img)
        inference_result = predictor.predict(
            image_array,
            preprocess=preprocess,
            conf_threshold=conf_threshold,
        )
        predictions = inference_result.detections
        inference_time_seconds = inference_result.inference_time_seconds
        img_inferred = Image.fromarray(inference_result.annotated_image)
        inferred_output = io.BytesIO()
        img_inferred.save(inferred_output, format='JPEG')
        inferred_data = base64.b64encode(inferred_output.getvalue()).decode('utf-8')

    return {
        "original_image": image_data_orig,
        "ground_truth_image": gt_data,
        "inferred_image": inferred_data,
        "predictions": predictions,
        "inference_time_seconds": inference_time_seconds,
    }


def parse_preprocess(value, default=None):
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized not in {'true', 'false'}:
        raise ValueError("Preprocessing must be either true or false.")
    return normalized == 'true'


def parse_confidence(value):
    if value is None or value == '':
        return None
    try:
        confidence = float(value)
    except ValueError as exc:
        raise ValueError("Confidence threshold must be a number between 0 and 1.") from exc
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    return confidence


def load_metrics():
    metrics_path = RESULTS_DIRECTORY / 'metrics.json'
    if not metrics_path.is_file():
        return None
    with metrics_path.open(encoding='utf-8') as metrics_file:
        metrics = json.load(metrics_file)
    if not isinstance(metrics, dict):
        raise ValueError(f"Evaluation metrics must contain a JSON object: {metrics_path}")
    return metrics


@app.route('/api/v1/health', methods=['GET'])
def health():
    return jsonify({"status": "success", "message": "API is running"}), 200


@app.route('/api/v1/metrics', methods=['GET'])
def api_metrics():
    metrics = load_metrics()
    if metrics is None:
        return jsonify({
            "status": "error",
            "message": "No evaluation metrics are available yet. Run the detection training and evaluation commands first.",
        }), 404
    return jsonify(metrics), 200


@app.route('/api/v1/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file part"}), 400

    files = request.files.getlist('file')
    if len(files) == 0:
        return jsonify({"status": "error", "message": "No selected file"}), 400

    for file in files:
        if not allowed_file(file.filename):
            return jsonify({"status": "error", "message": "Invalid file format"}), 400

    try:
        preprocess = parse_preprocess(request.form.get('preprocess'))
        conf_threshold = parse_confidence(
            request.form.get('conf_threshold', request.form.get('confidence'))
        )
    except ValueError as error:
        return jsonify({"status": "error", "message": str(error)}), 400

    if len(files) == 1:
        file = files[0]
        gt_file = request.files.get('gt_file')
        try:
            result = process_image(
                file,
                gt_file=gt_file,
                infer_model=True,
                preprocess=preprocess,
                conf_threshold=conf_threshold,
            )
            response = {
                "status": "success",
                "message": "Inference successful",
                "data": {
                    "original_image": result['original_image'],
                    "ground_truth_image": result['ground_truth_image'],
                    "inferred_image": result['inferred_image'],
                    "predictions": result['predictions'],
                    "inference_time_seconds": result['inference_time_seconds'],
                }
            }
            return jsonify(response), 200
        except Exception as e:
            return api_error_response(e)
    else:
        gt_file = request.files.get('gt_file')
        gt_json = None
        if gt_file:
            if not gt_file.filename.endswith('.json'):
                return jsonify({"status": "error", "message": "GT file must be a JSON"}), 400
            try:
                gt_json = json.load(gt_file)
            except Exception as e:
                return jsonify({"status": "error", "message": f"Error loading GT JSON: {str(e)}"}), 400

        results = []
        for file in files:
            try:
                result = process_image(
                    file,
                    gt_json=gt_json,
                    infer_model=True,
                    preprocess=preprocess,
                    conf_threshold=conf_threshold,
                )
                results.append({
                    "filename": file.filename,
                    "original_image": result['original_image'],
                    "ground_truth_image": result['ground_truth_image'],
                    "inferred_image": result['inferred_image'],
                    "predictions": result['predictions'],
                    "inference_time_seconds": result['inference_time_seconds'],
                })
            except Exception as e:
                return api_error_response(e, prefix=f"Error processing {file.filename}: ")

        response = {
            "status": "success",
            "message": "Inference successful for multiple files",
            "data": results
        }
        return jsonify(response), 200


# Ground Truth Visualization Endpoint
@app.route('/api/v1/ground-truth', methods=['POST'])
def ground_truth():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file part"}), 400

    file = request.files['file']
    gt_file = request.files.get('gt_file')

    if file.filename == '':
        return jsonify({"status": "error", "message": "No selected file"}), 400

    if file and allowed_file(file.filename):
        try:
            result = process_image(file, gt_file, infer_model=False)
            response = {
                "status": "success",
                "message": "Ground truth processed successfully",
                "data": {
                    "original_image": result['original_image'],
                    "ground_truth_image": result['ground_truth_image']
                }
            }
            return jsonify(response), 200
        except Exception as e:
            return api_error_response(e)

    return jsonify({"status": "error", "message": "Invalid file format"}), 400


# Front-end Endpoint
@app.route('/', methods=['GET', 'POST'])
def upload_file():
    message = None
    all_results = None
    selected_preprocess = predictor.preprocess_enabled
    confidence = predictor.conf_threshold
    if request.method == 'POST':
        files = request.files.getlist('file')

        if not files or all(f.filename == '' for f in files):
            message = 'Choose one or more JPG, JPEG, or PNG images.'
            return render_template(
                'index.html',
                message=message,
                selected_preprocess=selected_preprocess,
                confidence=confidence,
                using_default_weights=predictor.using_default_weights,
            )

        # Check if all files are allowed
        for f in files:
            if not allowed_file(f.filename):
                message = f'Unsupported file format for {f.filename}. Upload a JPG, JPEG, or PNG image.'
                return render_template(
                    'index.html',
                    message=message,
                    selected_preprocess=selected_preprocess,
                    confidence=confidence,
                    using_default_weights=predictor.using_default_weights,
                )

        try:
            confidence = parse_confidence(request.form.get('confidence'))
            if confidence is None:
                confidence = predictor.conf_threshold
            selected_preprocess = parse_preprocess(
                request.form.get('preprocess'),
                default=False,
            )
        except ValueError as error:
            return render_template(
                'index.html',
                message=str(error),
                selected_preprocess=selected_preprocess,
                confidence=confidence,
                using_default_weights=predictor.using_default_weights,
            )

        all_results = []
        for file in files:
            try:
                result = process_image(
                    file,
                    infer_model=True,
                    preprocess=selected_preprocess,
                    conf_threshold=confidence,
                )
                all_results.append({
                    "filename": file.filename,
                    **result,
                })
            except (InvalidImageError, ModelUnavailableError, ValueError, RuntimeError) as error:
                app.logger.warning("Could not process uploaded image %s: %s", file.filename, error)
                all_results.append({
                    "filename": file.filename,
                    "error": str(error),
                })

        message = 'Detection complete.'

    return render_template(
        'index.html',
        message=message,
        all_results=all_results,
        selected_preprocess=selected_preprocess,
        confidence=confidence,
        using_default_weights=predictor.using_default_weights,
    )


@app.route('/performance', methods=['GET'])
def performance():
    metrics = load_metrics()
    plot_files = {
        'Training curves': 'results.png',
        'PR curve': 'PR_curve.png',
        'F1 curve': 'F1_curve.png',
        'Confusion matrix': 'confusion_matrix.png',
    }
    available_plots = {
        label: filename
        for label, filename in plot_files.items()
        if (PLOTS_DIRECTORY / filename).is_file()
    }
    return render_template(
        'performance.html',
        metrics=metrics,
        available_plots=available_plots,
        using_default_weights=predictor.using_default_weights,
    )


@app.route('/pipeline', methods=['GET'])
def pipeline():
    return render_template(
        'pipeline.html',
        using_default_weights=predictor.using_default_weights,
    )


@app.route('/results/plots/<path:filename>', methods=['GET'])
def result_plot(filename):
    return send_from_directory(PLOTS_DIRECTORY, filename)


if __name__ == '__main__':
    print("\n" + "="*80)
    print("                 WEB APPLICATION IS RUNNING!")
    print("                 ===========================")
    print(f"\n        Please open your web browser and navigate to:")
    print(f"        \033[1m\033[96mhttp://localhost:{port}\033[0m")
    print("\n" + "="*80 + "\n")
    serve(app.wsgi_app, host=host, port=port)
