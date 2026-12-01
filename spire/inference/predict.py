"""Predict surface deformation and export a registered SEM overlay."""
import argparse
import glob
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

from spire.inference.coverage import CoverageModel
from spire.inference.texture import CROP, calibrate_pct, interpolate_patches, patch_features
from spire.paths import DATA_DIR, MODEL_DIR

DEFAULT_MODEL = MODEL_DIR / 'spire.json'


def load_model(path=DEFAULT_MODEL):
    path = Path(path)
    if not path.is_file() and path.resolve().parent == MODEL_DIR.with_name('model'):
        path = MODEL_DIR / path.name
    if path.suffix == '.json':
        with path.open(encoding='utf-8') as file:
            return CoverageModel.load(file)
    with path.open('rb') as file:
        return pickle.load(file)


def load_image(source):
    with Image.open(source) as image:
        if image.mode in {'I', 'I;16', 'I;16B', 'I;16L', 'F'}:
            values = np.asarray(image, dtype=np.float32)
            surface = values[:CROP]
            low, high = np.percentile(surface, (0.5, 99.5))
            if not np.isfinite([low, high]).all() or high <= low:
                raise ValueError('The SEM surface has no usable intensity range.')
            return np.clip((values - low) * (255 / (high - low)), 0, 255)
        return np.asarray(image.convert('L'), dtype=np.float32)


def parse_threshold(value):
    threshold = float(value)
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1.')
    return threshold


def overlay(img, prob, thr=None, alpha=0.45, swap=False, calibrate=True):
    """Blend the thresholded deformation field with the original SEM surface."""
    threshold = 0.5 if thr is None else parse_threshold(thr)
    deformed = prob >= threshold
    gray = np.clip(img[:prob.shape[0]], 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    red, green = np.array([255, 0, 0]), np.array([0, 200, 0])
    deformed_color, original_color = (red, green) if swap else (green, red)
    colors = np.where(deformed[..., None], deformed_color, original_color)
    result = np.rint((1 - alpha) * rgb + alpha * colors).astype(np.uint8)

    # Draw boundaries between classes without outlining the edge of the ROI.
    boundary = np.zeros(deformed.shape, dtype=bool)
    boundary[1:] |= deformed[1:] != deformed[:-1]
    boundary[:, 1:] |= deformed[:, 1:] != deformed[:, :-1]
    result[boundary] = (255, 255, 0)
    mean = float(prob.mean(dtype=np.float64) * 100)
    return result, calibrate_pct(mean) if calibrate else mean, float(deformed.mean() * 100)


def analyze_image(model, image, threshold=0.5, swap=False):
    features, ys, xs = patch_features(image)
    scores = model.patch_prob(features)
    field = interpolate_patches(scores, ys, xs, image[:CROP].shape)
    colored, _, area = overlay(image, field, thr=threshold, swap=swap, calibrate=False)
    return field, scores, colored, model.predict_pct(prob_map=field, features=features), area


def main():
    parser = argparse.ArgumentParser(description='Predict deformation on SEM images')
    parser.add_argument('images', nargs='+', help='Image paths or glob patterns')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--thr', type=parse_threshold, default=0.5)
    parser.add_argument('--swap', action='store_true', help='Use red for deformed surface')
    parser.add_argument('--out', type=Path, default=Path('results/overlays'))
    args = parser.parse_args()

    model = load_model(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for pattern in args.images:
        matches = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern))
        if not matches and Path(pattern).parent == Path('.'):
            matches = sorted(glob.glob(str(DATA_DIR / 'samples' / pattern)))
        if not matches:
            print(f'[ERROR] No images match: {pattern}')
            failed = True
        for path in matches:
            try:
                image = load_image(path)
                _, _, colored, coverage, area = analyze_image(model, image, args.thr, args.swap)
                output = args.out / (Path(path).stem.replace(' ', '_') + '_overlay.png')
                Image.fromarray(colored).save(output)
                print(f'{Path(path).name}: {coverage:.1f}% deformation, '
                      f'{area:.1f}% above threshold {args.thr:.2f} -> {output}')
            except (ValueError, OSError, Image.DecompressionBombError) as error:
                print(f'[ERROR] {path}: {error}')
                failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
