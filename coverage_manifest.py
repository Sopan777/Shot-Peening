"""Index archived SEM images and reconcile image-level coverage references."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

IMAGE_EXTENSIONS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'}
FIELDS = (
    'image_id', 'archive', 'member', 'fingerprint', 'session', 'session_source',
    'specimen', 'magnification', 'deformation_pct', 'label_scope', 'status', 'references', 'observed_labels',
)


def filename_key(path):
    return path.strip().replace('\\', '/').rsplit('/', 1)[-1].casefold()


def fallback_session(name):
    # Legacy filenames vary in whether a year is present. Group by day/month
    # conservatively until the lab provides explicit session IDs.
    date = re.search(r'\b(\d{1,2})-(\d{2})\b', name)
    return f'{int(date[1]):02}-{date[2]}' if date else ''


def read_csv(path, required):
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path.name} is missing columns: {", ".join(sorted(missing))}')
        return [{key: (value or '').strip() for key, value in row.items() if key is not None}
                for row in reader]


@dataclass(frozen=True)
class ImageEntry:
    archive: str
    member: str
    fingerprint: str


def index_archives(archives):
    if len({path.name for path in archives}) != len(archives):
        raise ValueError('Archive filenames must be unique.')
    entries = defaultdict(list)
    for path in archives:
        with ZipFile(path) as file:
            for info in file.infolist():
                if info.is_dir() or PurePosixPath(info.filename).suffix.casefold() not in IMAGE_EXTENSIONS:
                    continue
                key = filename_key(info.filename)
                fingerprint = f'{info.CRC:08x}:{info.file_size}'
                entries[key].append(ImageEntry(path.name, info.filename, fingerprint))
    if not entries:
        raise ValueError('No supported images were found in the archives.')
    return entries


def reference_rows(paths, index):
    if len({path.name for path in paths}) != len(paths):
        raise ValueError('Label CSV filenames must be unique.')
    by_image = defaultdict(list)
    unmatched = Counter()
    for path in paths:
        for row in read_csv(path, ('file', 'deformation_pct')):
            key = filename_key(row['file'])
            if key not in index:
                unmatched[path.name] += 1
                continue
            row['reference'] = path.name
            by_image[key].append(row)
    return by_image, unmatched


def one_value(rows, field):
    values = {row.get(field, '') for row in rows} - {''}
    return next(iter(values)) if len(values) == 1 else ''


def reconcile(rows):
    if not rows:
        return None, 'unlabeled'

    # Explicitly reviewed, image/ROI-level records can resolve historical disagreements.
    verified = [row for row in rows if row.get('label_scope', '').casefold() == 'image_roi']
    eligible = verified or [row for row in rows if not row.get('label_scope')]
    if not eligible:
        return None, 'review_required'

    try:
        values = {float(row['deformation_pct']) for row in eligible}
    except ValueError:
        return None, 'invalid_label'
    if any(not 0 <= value <= 100 for value in values):
        return None, 'invalid_label'
    if len(values) != 1:
        return None, 'conflicting_labels'
    return values.pop(), 'verified' if verified else 'matched'


def build_manifest(archives, labels):
    index = index_archives(archives)
    references, unmatched = reference_rows(labels, index)
    manifest = []
    for key, entries in sorted(index.items()):
        rows = references[key]
        verified = [row for row in rows if row.get('label_scope', '').casefold() == 'image_roi']
        metadata = verified or rows
        pct, status = reconcile(rows)
        explicit_session = one_value(metadata, 'session')
        specimen = one_value(metadata, 'specimen')
        ambiguous_metadata = any(len({r.get(field, '') for r in metadata} - {''}) > 1
                                 for field in ('session', 'specimen', 'magnification'))
        session = explicit_session or fallback_session(key)
        if ambiguous_metadata or (pct is not None and not (session or specimen)):
            status = 'review_required'
        for entry in entries:
            manifest.append(dict(
                image_id=key, archive=entry.archive, member=entry.member, fingerprint=entry.fingerprint,
                session=session, session_source='provided' if explicit_session else ('filename' if session else ''),
                specimen=specimen, magnification=one_value(metadata, 'magnification'),
                deformation_pct=pct if len(entries) == 1 else None,
                label_scope='image_roi' if status == 'verified' and len(entries) == 1 else '',
                status=status if len(entries) == 1 else 'ambiguous_filename',
                references=';'.join(sorted({row['reference'] for row in rows})),
                observed_labels=json.dumps(sorted({(row['reference'], row['deformation_pct']) for row in rows})),
            ))
    return manifest, unmatched


def assign_groups(rows):
    """Keep every connected specimen, session, and duplicate set in one fold."""
    parents = list(range(len(rows)))
    first = {}

    def root(idx):
        while parents[idx] != idx:
            parents[idx] = parents[parents[idx]]
            idx = parents[idx]
        return idx

    for idx, row in enumerate(rows):
        for field in ('session', 'specimen', 'fingerprint', 'image_id'):
            value = str(row.get(field, '')).strip().casefold()
            if value:
                prev = first.setdefault((field, value), idx)
                parents[root(idx)] = root(prev)
    return [root(idx) for idx in range(len(rows))]


def audit_summary(rows, unmatched):
    eligible = [row for row in rows if row['status'] in {'verified', 'matched'}]
    group_ids = assign_groups(rows)
    group_by_key = {row['image_id']: group for row, group in zip(rows, group_ids)}
    bands = [
        ('below_50', lambda value: value < 50),
        ('50_to_60', lambda value: 50 <= value <= 60),
        ('above_60_below_95', lambda value: 60 < value < 95),
        ('95_to_100', lambda value: value >= 95),
    ]
    stats = {}
    for name, includes in bands:
        subset = [row for row in eligible if includes(row['deformation_pct'])]
        stats[name] = {'images': len(subset), 'groups': len({group_by_key[row['image_id']] for row in subset})}
    return {
        'images': len(rows), 'status': dict(Counter(row['status'] for row in rows)),
        'unmatched_reference_rows': dict(unmatched), 'coverage': stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, nargs='+', required=True)
    parser.add_argument('--labels', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, default=Path('results/coverage_manifest.csv'))
    args = parser.parse_args()
    rows, unmatched = build_manifest(args.archives, args.labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(audit_summary(rows, unmatched), indent=2))
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
