"""Compare SPIRE's thresholded pixel map with independently drawn SEM masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from spire.training.coverage_manifest import read_csv
from spire.inference.predict import DEFAULT_MODEL, load_image, load_model, parse_threshold
from spire.inference.texture import pixel_map


def load_mask(path, image_shape, roi_shape):
    with Image.open(path) as mask:
        if mask.mode not in {'1', 'L'}:
            raise ValueError(f'Use a black-and-white PNG mask: {path.name}')
        pixels = np.asarray(mask)
    if pixels.shape == image_shape:
        pixels = pixels[:roi_shape[0]]
    if pixels.shape != roi_shape:
        raise ValueError(f'Mask must match the input image or its analyzed region: {path.name}')
    if not np.isin(pixels, (0, 255)).all() and pixels.dtype != np.bool_:
        raise ValueError(f'Mask must contain only black and white pixels: {path.name}')
    return pixels != 0


def mask_metrics(predicted, reference):
    if predicted.shape != reference.shape:
        raise ValueError('Predicted and reference masks must have the same shape.')
    intersection = np.count_nonzero(predicted & reference)
    union = np.count_nonzero(predicted | reference)
    count = np.count_nonzero(predicted) + np.count_nonzero(reference)
    area_error = (predicted.mean() - reference.mean()) * 100
    return (
        intersection / union if union else 1.0,
        2 * intersection / count if count else 1.0,
        area_error,
        abs(area_error),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--masks', type=Path, required=True, help='CSV with image and mask paths')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--threshold', type=parse_threshold, default=0.5)
    parser.add_argument('--out', type=Path, default=Path('results/overlay_validation.csv'))
    args = parser.parse_args()

    rows = read_csv(args.masks, ('image', 'mask'))
    if not rows:
        parser.error('The mask CSV is empty.')
    model = load_model(args.model)
    scores = []
    for row in rows:
        image = load_image(args.masks.parent / row['image'])
        field = pixel_map(model, image)
        mask = load_mask(args.masks.parent / row['mask'], image.shape, field.shape)
        scores.append(mask_metrics(field >= args.threshold, mask))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('image', 'mask', 'threshold', 'iou', 'dice', 'area_bias_pp', 'area_absolute_error_pp'))
        for row, metrics in zip(rows, scores):
            writer.writerow((row['image'], row['mask'], args.threshold, *metrics))
    iou, dice, bias, mae = np.mean(scores, axis=0)
    print(f'{len(scores)} images | IoU {iou:.3f} | Dice {dice:.3f} | area MAE {mae:.2f} pp '
          f'| area bias {bias:+.2f} pp')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
