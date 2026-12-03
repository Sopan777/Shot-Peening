"""SPIRE web interface for SEM deformation analysis."""
import base64
import io
import os
from pathlib import Path

import cv2
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError
import numpy as np

from spire.inference.batch import IMAGE_EXTENSIONS, image_digest, utc_time
from spire.inference.predict import DEFAULT_MODEL, analyze_image, load_image, load_model, parse_threshold
from spire.paths import DATA_DIR, ROOT_DIR
from spire.web.batch import register_batch_routes
from spire.web.history import MASTER_CSV, STORAGE_ERRORS, output_dir, publish_master

MODEL_PATH = Path(os.environ.get('SPIRE_MODEL_PATH', DEFAULT_MODEL))

app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=64 * 1024 * 1024,
    SPIRE_BATCH_ROOT=os.environ.get('SPIRE_BATCH_ROOT'),
    SPIRE_BATCH_OUTPUT=os.environ.get('SPIRE_BATCH_OUTPUT', str(ROOT_DIR / 'results' / 'batch')),
    SPIRE_TESSERACT=os.environ.get('SPIRE_TESSERACT'),
)
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(MODEL_PATH)
    return _MODEL


register_batch_routes(app, get_model, MODEL_PATH)


def encode_png(array):
    with io.BytesIO() as buffer:
        Image.fromarray(array).save(buffer, format='PNG', compress_level=2)
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


@app.get('/')
def index():
    return render_template(
        'index.html', batch_enabled=bool(app.config['SPIRE_BATCH_ROOT']),
        master_csv_path=str(output_dir(app) / MASTER_CSV),
    )


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error='Image upload exceeds 64 MB.'), 413


@app.post('/api/analyze')
def analyze():
    file = request.files.get('file')
    if file is None or not file.filename:
        return jsonify(error='Select an SEM image.'), 400
    filename = file.filename.replace('\\', '/').rsplit('/', 1)[-1]
    if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        return jsonify(error='Upload a TIFF, PNG, JPEG, or BMP image.'), 400

    scanned_at = utc_time()
    try:
        threshold = parse_threshold(request.form.get('thr', 0.5))
        swap = request.form.get('swap', 'false').lower() == 'true'
        image = load_image(file.stream)
    except (ValueError, UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        return jsonify(error=str(error)), 400

    try:
        model = get_model()
    except (OSError, ValueError):
        app.logger.exception('SEM model unavailable')
        return jsonify(error='SPIRE model file is unavailable.'), 503
    try:
        field, scores, overlay, coverage, area = analyze_image(model, image, threshold, swap)
    except ValueError as error:
        return jsonify(error=str(error)), 400

    roi = np.clip(image[:field.shape[0]], 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(np.rint(field * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    heatmap = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    hist, _ = np.histogram(scores, bins=10, range=(0, 1))
    estimate = round(coverage, 1)
    warning = None
    try:
        prediction = dict(
            file_name=filename, relative_path=filename, scanned_at_utc=scanned_at,
            estimated_deformation_pct=estimate, image_digest=image_digest(file.stream),
        )
        publish_master(output_dir(app), [prediction], single=True)
    except STORAGE_ERRORS:
        app.logger.exception('Unable to save single-image prediction history')
        warning = 'Analysis complete. SPIRE could not update the master CSV.'
    return jsonify(
        success=True, filename=filename, mean_pct=estimate, history_warning=warning,
        binary_pct=round(area, 1), threshold=threshold, swapped=swap,
        width=image.shape[1], height=image.shape[0], cropped_height=field.shape[0],
        original_image=encode_png(roi), overlay_image=encode_png(overlay),
        heatmap_image=encode_png(heatmap),
        patch_stats={
            'min': round(float(scores.min() * 100), 1),
            'max': round(float(scores.max() * 100), 1),
            'std': round(float(scores.std() * 100), 1),
            'total_patches': scores.size,
            'hist_counts': hist.tolist(),
            'hist_bins': [f'{start}-{start + 10}%' for start in range(0, 100, 10)],
        },
    )


@app.get('/api/predictions/csv')
def download_master():
    try:
        path = publish_master(output_dir(app))
        response = send_file(path, mimetype='text/csv', as_attachment=True, conditional=False,
                             download_name='spire_predictions_master.csv')
    except STORAGE_ERRORS:
        app.logger.exception('Unable to download the master CSV')
        return jsonify(error='The master CSV is unavailable. Check the configured output folder.'), 503
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/api/sample/<name>')
def get_sample(name):
    if Path(name).name == name and Path(name).suffix.lower() in IMAGE_EXTENSIONS:
        for directory in (DATA_DIR / 'samples', ROOT_DIR, DATA_DIR / 'Test sp', DATA_DIR / 'images'):
            sample = directory / name
            if sample.is_file():
                return send_file(sample)
    return jsonify(error='Sample image not found.'), 404


def main():
    app.run(host='127.0.0.1', port=5000)


if __name__ == '__main__':
    main()
