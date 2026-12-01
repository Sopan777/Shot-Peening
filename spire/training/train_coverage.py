"""Train the SPIRE image-level estimator and optionally reproduce the grouped benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from spire.inference.coverage import CoverageModel, describe_texture
from spire.inference.predict import DEFAULT_MODEL, load_image, load_model
from spire.inference.texture import CROP, LLPModel, calibrate_pct, compute_sample_weights, patch_features


def load_records(labels_path, images_dir, archives):
    index = {}
    for archive in archives:
        with ZipFile(archive) as file:
            for member in file.namelist():
                if not member.endswith('/'):
                    key = member.replace('\\', '/').rsplit('/', 1)[-1].casefold()
                    if key in index:
                        raise ValueError(f'Duplicate archive image name: {member}')
                    index[key] = (archive, member)

    with labels_path.open(encoding='utf-8-sig', newline='') as file:
        records = []
        seen = set()
        for row in csv.DictReader(file):
            path = row['file'].strip()
            name = path.replace('\\', '/').rsplit('/', 1)[-1]
            key = name.casefold()
            if key in seen:
                raise ValueError(f'Duplicate image label: {name}')
            seen.add(key)
            actual = float(row['deformation_pct'])
            if not 0 <= actual <= 100:
                raise ValueError(f'Coverage outside [0, 100]: {name}')
            group = row.get('session', '').strip()
            if not group:
                date = re.search(r'\b(\d{1,2})-(\d{2})\b', name)
                if date is None:
                    raise ValueError(f'Add a session column for filename without a date: {name}')
                group = f'{int(date[1]):02}-{date[2]}'
            if archives:
                if key not in index:
                    raise FileNotFoundError(f'No archive contains {name}')
                source = index[key]
            else:
                source = Path(path)
                if not source.is_file():
                    source = images_dir / name
                if not source.is_file():
                    raise FileNotFoundError(f'No image file found for {name}')
            records.append((source, actual, group))
    if not records:
        raise ValueError('The label CSV contains no images.')
    return records


def extract(source, actual, group):
    cv2.setNumThreads(1)
    if isinstance(source, tuple):
        archive, member = source
        with ZipFile(archive) as file:
            image = load_image(io.BytesIO(file.read(member)))
    else:
        image = load_image(source)
    features, _, _ = patch_features(image)
    return features, image.shape[1], actual, group


def extract_record(record):
    return extract(*record)


def fit_coverage(descriptors, labels, local_model, weight_power=0.3):
    # Partial inverse-frequency weighting protects underrepresented coverage ranges.
    weight = compute_sample_weights(labels) ** weight_power
    center = descriptors.mean(axis=0)
    scale = descriptors.std(axis=0)
    scale[scale <= 1e-12] = 1
    scaled = (descriptors - center) / scale
    mean_scaled = np.average(scaled, axis=0, weights=weight)
    mean_coverage = np.average(labels, weights=weight)
    x = scaled - mean_scaled
    xtw = x.T * weight
    regularization = 10 * np.eye(x.shape[1])
    coefficients = np.linalg.solve(xtw @ x + regularization, xtw @ (labels - mean_coverage))
    intercept = mean_coverage - mean_scaled @ coefficients
    return CoverageModel(local_model, center, scale, coefficients, intercept)


def report(name, expected, predicted):
    error = np.asarray(predicted) - expected
    groups = {'All': np.ones(len(expected), dtype=bool), '≤60%': expected <= 60, '≥95%': expected >= 95}
    for band, mask in groups.items():
        if mask.any():
            delta = error[mask]
            print(f'{name:12} {band:4} n={len(delta):3}  MAE={abs(delta).mean():.2f}  '
                  f'RMSE={np.sqrt(np.mean(delta ** 2)):.2f}  Bias={delta.mean():+.2f} pp')


def benchmark(patches, widths, descriptors, labels, groups, local_model):
    sessions = np.unique(groups)
    if len(sessions) < 4:
        raise ValueError('At least four sessions are required for a grouped benchmark.')
    shuffled = np.random.RandomState(402).permutation(sessions)
    test = np.isin(groups, shuffled[:int(np.ceil(len(sessions) * 0.25))])
    print(f'Train: {(~test).sum()} images. Test: {test.sum()} images across {len(set(groups[test]))} sessions.',
          flush=True)
    train_features = [patches[i] for i in np.flatnonzero(~test)]
    baseline = LLPModel().fit(train_features, labels[~test])
    candidate = fit_coverage(descriptors[~test], labels[~test], local_model)
    baseline_predictions, new_predictions = [], []
    for i in np.flatnonzero(test):
        score = baseline.patch_prob(patches[i]).astype(np.float32)
        field = cv2.resize(score, (widths[i], CROP), interpolation=cv2.INTER_LINEAR)
        baseline_predictions.append(calibrate_pct(gaussian_filter(field, 1).mean(dtype=np.float64) * 100))
        new_predictions.append(candidate.predict_pct(features=patches[i]))
    report('Legacy LLP', labels[test], baseline_predictions)
    report('SPIRE', labels[test], new_predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--images-dir', type=Path)
    sources.add_argument('--archives', type=Path, nargs='+')
    parser.add_argument('--local-model', type=Path, default=DEFAULT_MODEL.with_name('sp_model.pkl'))
    parser.add_argument('--out', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()

    records = load_records(args.labels, args.images_dir, args.archives or [])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(extract_record, records, chunksize=4))
    patches, widths, targets, sessions = zip(*rows)
    descriptors = np.stack([describe_texture(features) for features in patches])
    labels, groups = np.asarray(targets), np.asarray(sessions)
    local_model = load_model(args.local_model)
    if args.benchmark:
        benchmark(patches, widths, descriptors, labels, groups, local_model)
    model = fit_coverage(descriptors, labels, local_model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8') as file:
        model.save(file)
    print(f'Saved {args.out} using {len(labels)} images from {len(set(groups))} sessions.')


if __name__ == '__main__':
    main()
