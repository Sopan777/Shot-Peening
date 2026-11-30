"""
SPIRE - Shot Peening Image Recognition Engine Web Server
Flask web server providing drag & drop upload, deformation analysis, and side-by-side overlay inspection.
"""
import os, sys, pickle, io, base64
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'sp_model.pkl')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
RESULTS_DIR = os.path.join(BASE_DIR, 'results', 'overlays')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from sp_model import patch_features, pixel_map, CROP
from predict import overlay

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64MB max upload
ALLOWED_EXTENSIONS = {'tif', 'tiff', 'png', 'jpg', 'jpeg', 'bmp'}

# Cache loaded model in memory
_MODEL = None

def get_model():
    global _MODEL
    if _MODEL is None:
        if os.path.exists(MODEL_PATH):
            _MODEL = pickle.load(open(MODEL_PATH, 'rb'))
        else:
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return _MODEL

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def image_to_base64_jpeg(img_array, quality=90):
    """Convert numpy array (RGB) to base64 data URL."""
    im = Image.fromarray(img_array.astype(np.uint8))
    buffered = io.BytesIO()
    im.save(buffered, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in request'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': f'Unsupported file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_DIR, filename)
    file.save(save_path)

    # Optional parameters
    thr = float(request.form.get('thr', 0.5))
    swap = request.form.get('swap', 'false').lower() == 'true'

    try:
        model = get_model()
        
        # Load and convert image
        pil_img = Image.open(save_path)
        img_gray = np.array(pil_img.convert('L')).astype(np.float32)
        
        # Original cropped preview (RGB)
        cropped_gray = np.clip(img_gray[:CROP], 0, 255).astype(np.uint8)
        orig_rgb = np.stack([cropped_gray] * 3, axis=-1)

        # Compute per-pixel deformation probability map
        prob_map = pixel_map(model, img_gray)
        
        # Compute overlays and metrics
        overlay_rgb, mean_pct, binary_pct = overlay(img_gray, prob_map, thr=thr, swap=swap)
        
        # Save overlay image to results folder
        out_name = os.path.splitext(filename)[0].replace(' ', '_') + '_overlay.png'
        out_path = os.path.join(RESULTS_DIR, out_name)
        Image.fromarray(overlay_rgb).save(out_path)

        # Convert images to base64 for instant frontend rendering
        orig_b64 = image_to_base64_jpeg(orig_rgb)
        overlay_b64 = image_to_base64_jpeg(overlay_rgb)

        # Heatmap (colormap for detailed visualization)
        prob_uint8 = (np.clip(prob_map, 0, 1) * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(prob_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        heatmap_b64 = image_to_base64_jpeg(heatmap_rgb)

        # Distribution histogram of patch probabilities
        X, _, _ = patch_features(img_gray)
        patch_probs = model.patch_prob(X).ravel()
        hist, bin_edges = np.histogram(patch_probs, bins=10, range=(0, 1))

        return jsonify({
            'success': True,
            'filename': filename,
            'mean_pct': round(mean_pct, 1),
            'binary_pct': round(binary_pct, 1),
            'threshold': thr,
            'width': img_gray.shape[1],
            'height': img_gray.shape[0],
            'cropped_height': CROP,
            'original_image': orig_b64,
            'overlay_image': overlay_b64,
            'heatmap_image': heatmap_b64,
            'patch_stats': {
                'min': round(float(patch_probs.min() * 100), 1),
                'max': round(float(patch_probs.max() * 100), 1),
                'std': round(float(patch_probs.std() * 100), 1),
                'total_patches': int(len(patch_probs)),
                'hist_counts': [int(x) for x in hist],
                'hist_bins': [f"{int(bin_edges[i]*100)}-{int(bin_edges[i+1]*100)}%" for i in range(10)]
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sample/<name>', methods=['GET'])
def get_sample(name):
    # Load sample image from data or root
    safe_name = os.path.basename(name)
    candidates = [
        os.path.join(BASE_DIR, safe_name),
        os.path.join(BASE_DIR, 'data', 'Test sp', safe_name),
        os.path.join(BASE_DIR, 'data', 'images', safe_name)
    ]
    for c in candidates:
        if os.path.exists(c):
            return send_file(c)
    return jsonify({'error': 'Sample image not found'}), 404

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 SPIRE: Shot Peening Image Recognition Engine Web Server")
    print("📍 Running on: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)

