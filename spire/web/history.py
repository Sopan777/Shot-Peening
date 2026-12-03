"""Persist image predictions and publish the same four-column CSV for Power BI."""
from contextlib import closing, contextmanager
import csv
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from spire.inference.batch import FIELDS, safe_csv_row

MASTER_CSV = 'spire_predictions_latest.csv'
STORAGE_ERRORS = (OSError, sqlite3.Error, csv.Error)


def output_dir(app):
    return Path(app.config['SPIRE_BATCH_OUTPUT']).expanduser().resolve()


def path_key(path):
    return 'path:' + os.path.normcase(path)


def save_row(db, path, name, date, value, digest, single=False):
    key = f'upload:{digest}:{name}' if single else path_key(path)
    existing = db.execute('SELECT image_key FROM predictions WHERE image_key = ?', (key,)).fetchone()
    if not existing and digest:
        if single:
            matches = db.execute(
                """SELECT image_key FROM predictions
                   WHERE digest = ? AND file_name = ? AND image_key LIKE 'path:%' LIMIT 2""",
                (digest, name),
            ).fetchall()
            if len(matches) == 1:
                db.execute(
                    'UPDATE predictions SET estimated_deformation_pct = ? WHERE image_key = ? '
                    'AND estimated_deformation_pct <> ?', (value, matches[0][0], value),
                )
                return
        else:
            # A later folder upload can supply the path missing from a single upload.
            db.execute(
                'UPDATE predictions SET image_key = ?, file_path = ? WHERE image_key = ?',
                (key, path, f'upload:{digest}:{name}'),
            )
    db.execute(
        """INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(image_key) DO UPDATE SET
               estimated_deformation_pct = excluded.estimated_deformation_pct,
               digest = excluded.digest
           WHERE predictions.estimated_deformation_pct <> excluded.estimated_deformation_pct
              OR predictions.digest IS NOT excluded.digest""",
        (key, date, value, name, path, digest),
    )


def restore_csv(db, path):
    if not path.is_file():
        return
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if any(row.get(field) is None for field in FIELDS):
                raise csv.Error('Invalid existing SPIRE CSV.')
            name, source = (row[field].removeprefix("'") if row[field].startswith("'")
                            and row[field][1:].lstrip().startswith(('=', '+', '-', '@')) else row[field]
                            for field in ('file_name', 'file_path'))
            save_row(db, source, name, row['date'], row['estimated_deformation_pct'], None)


@contextmanager
def transaction(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / 'spire_predictions.sqlite3', timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        yield db


def initialize(db, path):
    db.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
               image_key TEXT PRIMARY KEY, date TEXT NOT NULL,
               estimated_deformation_pct REAL NOT NULL, file_name TEXT NOT NULL,
               file_path TEXT NOT NULL, digest TEXT
           )"""
    )
    db.execute('CREATE INDEX IF NOT EXISTS prediction_content ON predictions (digest, file_name)')
    db.execute(
        """CREATE TABLE IF NOT EXISTS export_state (
               id INTEGER PRIMARY KEY CHECK (id = 1), pending INTEGER NOT NULL
           )"""
    )
    if db.execute('INSERT OR IGNORE INTO export_state VALUES (1, 1)').rowcount:
        restore_csv(db, path)


def publish_master(directory, rows=(), *, single=False):
    path = directory / MASTER_CSV
    with transaction(directory) as db:
        initialize(db, path)
        changes = db.total_changes
        for row in rows:
            save_row(
                db, row.get('source_path') or row['relative_path'], row['file_name'],
                row['scanned_at_utc'][:10], row['estimated_deformation_pct'],
                row.get('image_digest'), single=single,
            )
        if db.total_changes != changes:
            db.execute('UPDATE export_state SET pending = 1')
    # Commit predictions before publishing so a failed export can be retried on download.
    with transaction(directory) as db:
        if not db.execute('SELECT pending FROM export_state').fetchone()[0] and path.is_file():
            return path
        pending = path.with_name(f'.master-{uuid4().hex}.tmp')
        try:
            with pending.open('x', newline='', encoding='utf-8-sig') as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                for row in db.execute(
                    """SELECT date, estimated_deformation_pct, file_name, file_path FROM predictions
                       ORDER BY date DESC, file_path COLLATE NOCASE, image_key"""
                ):
                    writer.writerow(safe_csv_row(dict(zip(FIELDS, row))))
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        db.execute('UPDATE export_state SET pending = 0')
    return path
