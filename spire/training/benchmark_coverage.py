"""Compare SPIRE estimators on grouped development folds or a reserved verified test set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from spire.training.coverage_manifest import FIELDS, assign_groups, read_csv
from spire.inference.coverage import describe_texture
from spire.inference.predict import DEFAULT_MODEL, load_image, load_model
from spire.inference.texture import compute_sample_weights, patch_features
from spire.training.train_coverage import fit_coverage

CANDIDATES = ('ridge', 'ridge_unweighted', 'ridge_calibrated', 'catboost', 'catboost_weighted')


def extract_descriptor(source):
    archive, member, fingerprint = source
    cv2.setNumThreads(1)
    with ZipFile(archive) as file:
        info = file.getinfo(member)
        if f'{info.CRC:08x}:{info.file_size}' != fingerprint:
            raise ValueError(f'Archive member changed since audit: {member}')
        image = load_image(io.BytesIO(file.read(info)))
    return describe_texture(patch_features(image)[0])


def load_cohort(manifest, archives, holdout_sessions):
    rows = read_csv(manifest, FIELDS)
    groups = np.asarray(assign_groups(rows))
    sessions = {row['session'].casefold() for row in rows} - {''}
    missing = holdout_sessions - sessions
    if missing:
        raise ValueError(f'Holdout sessions absent from manifest: {", ".join(sorted(missing))}')
    reserved = set(groups[[row['session'].casefold() in holdout_sessions for row in rows]])
    by_name = {path.name: path for path in archives}
    if len(by_name) != len(archives):
        raise ValueError('Archive filenames must be unique.')

    cohort, sources, labels, cohort_groups, test = [], [], [], [], []
    for row, group in zip(rows, groups):
        is_test = group in reserved
        if is_test and (row['status'] != 'verified' or row['label_scope'] != 'image_roi'):
            continue
        if row['status'] not in {'matched', 'verified'}:
            continue
        if row['archive'] not in by_name:
            raise ValueError(f'Missing archive: {row["archive"]}')
        label = float(row['deformation_pct'])
        if not 0 <= label <= 100:
            raise ValueError(f'Coverage outside [0, 100]: {row["image_id"]}')
        cohort.append(row)
        sources.append((by_name[row['archive']], row['member'], row['fingerprint']))
        labels.append(label)
        cohort_groups.append(group)
        test.append(is_test)
    if not cohort:
        raise ValueError('No eligible labeled images were found.')
    return cohort, sources, np.asarray(labels), np.asarray(cohort_groups), np.asarray(test)


def grouped_folds(groups, max_folds):
    from sklearn.model_selection import GroupKFold

    count = len(np.unique(groups))
    if count < 2:
        raise ValueError('Each benchmark training partition needs at least two independent groups.')
    return GroupKFold(n_splits=min(count, max_folds)).split(groups, groups=groups)


def fit_estimator(name, features, labels, groups, local_model, threads):
    if name in {'catboost', 'catboost_weighted'}:
        from catboost import CatBoostRegressor

        weights = compute_sample_weights(labels) ** 0.3 if name == 'catboost_weighted' else None
        model = CatBoostRegressor(
            iterations=300, depth=4, learning_rate=0.05, loss_function='RMSE',
            random_seed=402, thread_count=threads, allow_writing_files=False, verbose=False,
        )
        model.fit(features, labels, sample_weight=weights)
        return model.predict

    power = 0 if name == 'ridge_unweighted' else 0.3
    model = fit_coverage(features, labels, local_model, weight_power=power)
    if name != 'ridge_calibrated':
        return model.predict_descriptors

    from sklearn.isotonic import IsotonicRegression

    oof = np.empty(len(labels))
    for train, validation in grouped_folds(groups, 4):
        fold = fit_coverage(features[train], labels[train], local_model, weight_power=power)
        oof[validation] = fold.predict_descriptors(features[validation])
    calibrator = IsotonicRegression(y_min=0, y_max=100, out_of_bounds='clip').fit(oof, labels)

    def predict(features):
        return calibrator.predict(model.predict_descriptors(features))

    return predict


def development_predictions(features, labels, groups, local_model, threads, folds):
    if len(np.unique(groups)) < 3:
        raise ValueError('The development benchmark needs at least three independent groups.')
    predictions = {name: np.empty(len(labels)) for name in CANDIDATES}
    fold_ids = np.empty(len(labels), dtype=int)
    for fold, (train, validation) in enumerate(grouped_folds(groups, folds), 1):
        fold_ids[validation] = fold
        for name in CANDIDATES:
            fit = fit_estimator(name, features[train], labels[train], groups[train], local_model, threads)
            predictions[name][validation] = np.clip(fit(features[validation]), 0, 100)
        print(f'Completed development fold {fold}', flush=True)
    return predictions, fold_ids


def summarize(labels, predictions, groups, threshold=None, window=5):
    errors = predictions - labels
    bands = {
        'all': np.ones(len(labels), dtype=bool),
        'below_50': labels < 50,
        'at_or_below_60': labels <= 60,
        'above_60_below_95': (labels > 60) & (labels < 95),
        '95_to_100': labels >= 95,
    }
    if threshold is not None:
        bands['near_threshold'] = np.abs(labels - threshold) <= window
    metrics = {}
    for name, mask in bands.items():
        subset = errors[mask]
        stats = {
            'images': int(mask.sum()), 'groups': len(np.unique(groups[mask])),
            'mae_pp': float(np.abs(subset).mean()) if subset.size else None,
            'bias_pp': float(subset.mean()) if subset.size else None,
        }
        if threshold is not None and name in {'all', 'near_threshold'}:
            actual_pass = labels[mask] >= threshold
            predicted_pass = predictions[mask] >= threshold
            stats.update(
                actual_passes=int(actual_pass.sum()), actual_failures=int((~actual_pass).sum()),
                false_passes=int((~actual_pass & predicted_pass).sum()),
                false_failures=int((actual_pass & ~predicted_pass).sum()),
            )
        metrics[name] = stats
    return metrics


def write_report(output, protocol, manifest, rows, labels, groups, fold_ids, predictions, threshold, window):
    output.mkdir(parents=True, exist_ok=True)
    metrics = {name: summarize(labels, values, groups, threshold, window)
               for name, values in predictions.items()}
    with (output / 'metrics.json').open('w', encoding='utf-8') as file:
        json.dump({
            'protocol': protocol, 'manifest_sha256': sha256(manifest.read_bytes()).hexdigest(),
            'acceptance_threshold': threshold, 'threshold_window_pp': window,
            'candidates': metrics,
        }, file, indent=2, allow_nan=False)
        file.write('\n')
    with (output / 'predictions.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('image_id', 'label_status', 'session', 'group', 'fold', 'actual_pct', *predictions))
        for index, row in enumerate(rows):
            writer.writerow((row['image_id'], row['status'], row['session'], groups[index],
                             fold_ids[index], labels[index], *(p[index] for p in predictions.values())))
    for name, model in metrics.items():
        overall, high = model['all'], model['95_to_100']
        high_bias = f"{high['bias_pp']:+.2f} pp" if high['bias_pp'] is not None else 'unmeasured'
        print(f"{name:18} MAE {overall['mae_pp']:.2f} pp  |  95–100% bias {high_bias}")
    print(f'Wrote benchmark to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--archives', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, default=Path('results/coverage_benchmark'))
    parser.add_argument('--jobs', type=int, default=1, help='Image feature extraction processes')
    parser.add_argument('--threads', type=int, default=4, help='CatBoost CPU threads')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--holdout-sessions', type=Path, help='Text file with one reserved session ID per line')
    parser.add_argument('--candidate', choices=CANDIDATES, help='Previously selected model for final testing')
    parser.add_argument('--threshold', type=float, help='Lab coverage threshold, with coverage >= threshold passing')
    parser.add_argument('--threshold-window', type=float, default=5)
    args = parser.parse_args()

    if args.jobs < 1 or args.threads < 1 or args.folds < 2:
        parser.error('Use at least one process/thread and two folds.')
    if args.threshold is not None and not 0 <= args.threshold <= 100:
        parser.error('Threshold must be between 0 and 100.')
    if not 0 <= args.threshold_window <= 100:
        parser.error('Threshold window must be between 0 and 100.')
    if args.candidate and not args.holdout_sessions:
        parser.error('Final testing requires --holdout-sessions.')
    holdout = set()
    if args.holdout_sessions:
        holdout = {line.strip().casefold() for line in args.holdout_sessions.read_text(encoding='utf-8-sig').splitlines()
                   if line.strip()}
        if not holdout:
            parser.error('The holdout session list is empty.')

    rows, sources, labels, groups, test = load_cohort(args.manifest, args.archives, holdout)
    if len(np.unique(groups[~test])) < 3:
        parser.error('The development cohort needs at least three independent groups.')
    if args.candidate:
        reviewed_sessions = {row['session'].casefold() for row, is_test in zip(rows, test) if is_test}
        missing = holdout - reviewed_sessions
        if missing:
            parser.error(f'Reserved sessions need reviewed image_roi labels: {", ".join(sorted(missing))}')
    active = np.ones(len(rows), dtype=bool) if args.candidate else ~test
    local_model = load_model(DEFAULT_MODEL)
    print(f'Extracting descriptors from {active.sum()} images', flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        features = np.stack(list(pool.map(
            extract_descriptor, (source for source, use in zip(sources, active) if use), chunksize=4,
        )))
    if args.candidate:
        predictions = {'current_release': local_model.predict_descriptors(features[test])}
        for name in dict.fromkeys(('ridge', args.candidate)):
            fit = fit_estimator(name, features[~test], labels[~test], groups[~test], local_model, args.threads)
            predictions[name] = np.clip(fit(features[test]), 0, 100)
        subset, fold_ids, protocol = test, np.zeros(test.sum(), dtype=int), 'reserved_test'
    else:
        predictions, fold_ids = development_predictions(
            features, labels[~test], groups[~test], local_model, args.threads, args.folds,
        )
        subset, protocol = ~test, 'development_grouped_cv'
    report_rows = [row for row, use in zip(rows, subset) if use]
    write_report(args.out, protocol, args.manifest, report_rows, labels[subset], groups[subset],
                 fold_ids, predictions, args.threshold, args.threshold_window)


if __name__ == '__main__':
    main()
