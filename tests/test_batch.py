from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from app import app
from spire.inference.batch import detect_magnification, image_digest, sem_metadata
from spire.web.history import MASTER_CSV, publish_master

EXPORT_FIELDS = ('date', 'estimated_deformation_pct', 'file_name', 'file_path')
SAMPLE = Path(__file__).resolve().parents[1] / 'data' / 'samples' / 'SP Over NB 05-01-26 Stn-2-3.tif'


class BatchTests(unittest.TestCase):
    def test_sem_metadata_takes_precedence_over_filename(self):
        with Image.open(SAMPLE) as image:
            metadata = sem_metadata(image)
            self.assertEqual(detect_magnification(image, 'named-1000x.tif', metadata), (500, 'metadata'))
        with Image.new('L', (1024, 768)) as image:
            self.assertEqual(detect_magnification(image, 'scan_500x.png', ''), (500, 'filename'))
            self.assertEqual(detect_magnification(image, '500x500.png', ''), (None, 'unverified'))
            self.assertEqual(detect_magnification(image, 'scan.png', 'Mag = 500 X\nMag = 1000 X'),
                             (None, 'conflicting_metadata'))
            with patch('spire.inference.batch.ocr_caption', return_value='Mag =\n500 X'):
                self.assertEqual(detect_magnification(image, 'scan.png', '', 'tesseract'), (500, 'caption_ocr'))

    def test_batch_scans_subfolders_and_exports_power_bi_csv(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / 'SEM'
            nested = folder / 'station'
            nested.mkdir(parents=True)
            shutil.copyfile(SAMPLE, nested / 'station.tif')
            with Image.open(SAMPLE) as image:
                tags = ImageFileDirectory_v2()
                tags[34118] = 'AP_MAG\nMag =    1000 X'
                image.save(folder / 'non500x.tif', tiffinfo=tags)
            with Image.new('L', (64, 64)) as image:
                image.save(folder / 'unknown.png')
            (folder / 'broken.jpg').write_bytes(b'not an image')
            (folder / 'ignored.txt').write_text('notes', encoding='utf-8')
            with patch.dict(app.config, SPIRE_BATCH_ROOT=str(folder), SPIRE_BATCH_OUTPUT=str(base / 'out')):
                with app.test_client() as client:
                    self.assertEqual(client.post('/api/batches', json={'folder': str(base)}).status_code, 400)
                    started = client.post('/api/batches', json={'folder': str(folder), 'threshold': 0.65})
                    self.assertEqual(started.status_code, 202)
                    deadline = time.monotonic() + 10
                    while True:
                        status = client.get(started.json['status_url']).json
                        if status['phase'] in {'complete', 'failed'} or time.monotonic() > deadline:
                            break
                        time.sleep(0.02)
                    self.assertEqual(status['phase'], 'complete', status)
                    self.assertEqual((status['total'], status['predicted'], status['skipped'],
                                      status['unverified'], status['error']), (4, 1, 1, 1, 1))
                    with client.get(status['download_url']) as download:
                        self.assertEqual(download.status_code, 200)
                        self.assertEqual(download.data, Path(status['power_bi_path']).read_bytes())
                        export = csv.DictReader(io.StringIO(download.data.decode('utf-8-sig')))
                        self.assertEqual(tuple(export.fieldnames), EXPORT_FIELDS)
                        predicted, = list(export)
            self.assertEqual(predicted['file_path'], str(nested.resolve() / 'station.tif'))
            self.assertEqual(predicted['file_name'], 'station.tif')
            self.assertRegex(predicted['date'], r'^\d{4}-\d{2}-\d{2}$')
            self.assertGreater(float(predicted['estimated_deformation_pct']), 0)

    def test_browser_folder_exports_without_server_folder_config(self):
        with TemporaryDirectory() as temp, patch.dict(
                app.config, SPIRE_BATCH_ROOT=None, SPIRE_BATCH_OUTPUT=temp):
            with app.test_client() as client:
                self.assertIn(b'webkitdirectory', client.get('/').data)
                started = client.post('/api/batches/browser', json={
                    'total': 2, 'threshold': '0.65', 'caption_ocr': False,
                })
                self.assertEqual(started.status_code, 201)
                job = started.json
                self.assertEqual(client.post(job['finish_url']).status_code, 409)
                first = client.post(job['image_url'], data={
                    'file': (io.BytesIO(SAMPLE.read_bytes()), 'original.tif'),
                    'path': 'SEM/station/original.tif', 'index': '0',
                })
                self.assertEqual(first.json, {'status': 'predicted'})
                with io.BytesIO() as buffer:
                    Image.new('L', (64, 64)).save(buffer, format='PNG')
                    buffer.seek(0)
                    second = client.post(job['image_url'], data={
                        'file': (buffer, 'scan_2000x.png'), 'path': 'SEM/scan_2000x.png', 'index': '1',
                    })
                self.assertEqual(second.json, {'status': 'skipped'})
                done = client.post(job['finish_url']).json
                self.assertEqual((done['phase'], done['predicted'], done['skipped']), ('complete', 1, 1))
                self.assertEqual(client.get(job['status_url']).json['download_url'], done['download_url'])
                with client.get(done['download_url']) as response:
                    self.assertEqual(response.status_code, 200)
                    export = csv.DictReader(io.StringIO(response.data.decode('utf-8-sig')))
                    self.assertEqual(tuple(export.fieldnames), EXPORT_FIELDS)
                    row, = list(export)
                self.assertEqual(row['file_path'], 'SEM/station/original.tif')
                self.assertEqual(row['file_name'], 'original.tif')


    def test_folder_reruns_and_single_uploads_share_date_sorted_history(self):
        def lookup(client):
            with client.get('/api/predictions/csv') as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn('spire_predictions_master.csv', response.headers['Content-Disposition'])
                rows = csv.DictReader(io.StringIO(response.data.decode('utf-8-sig')))
                self.assertEqual(tuple(rows.fieldnames), EXPORT_FIELDS)
                return list(rows)

        def run_folder(client, date, estimate):
            with patch('spire.web.batch.utc_time', return_value=date):
                run = client.post('/api/batches/browser', json={'total': 1, 'caption_ocr': False}).json
            def predict(stream, row, *_args):
                return dict(row, status='predicted', estimated_deformation_pct=estimate,
                            image_digest=image_digest(stream))
            with patch('spire.web.batch.analyze_stream', side_effect=predict):
                uploaded = client.post(run['image_url'], data={
                    'file': (io.BytesIO(SAMPLE.read_bytes()), SAMPLE.name),
                    'path': f'SEM/station/{SAMPLE.name}', 'index': '0',
                })
                self.assertEqual(uploaded.status_code, 200)
            self.assertIsNone(client.post(run['finish_url']).json.get('warning'))

        with TemporaryDirectory() as output, patch.dict(app.config, SPIRE_BATCH_OUTPUT=output):
            with app.test_client() as client:
                self.assertEqual(lookup(client), [])
                run_folder(client, '2026-11-28T10:00:00+00:00', 46.5)
                initial, = lookup(client)
                run_folder(client, '2026-11-29T10:00:00+00:00', 46.5)
                self.assertEqual(lookup(client), [initial])
                run_folder(client, '2026-11-30T10:00:00+00:00', 49.5)
                updated, = lookup(client)
                self.assertEqual(updated, dict(initial, estimated_deformation_pct='49.5'))

                single_name = 'another image.tif'
                with patch('spire.web.app.utc_time', return_value='2026-12-01T10:00:00+00:00'):
                    for _ in range(2):
                        result = client.post('/api/analyze', data={
                            'file': (io.BytesIO(SAMPLE.read_bytes()), single_name),
                        })
                        self.assertEqual(result.status_code, 200)
                        self.assertIsNone(result.json['history_warning'])
                single, folder = lookup(client)
                self.assertEqual(single['file_name'], single_name)
                self.assertEqual(single['date'], '2026-12-01')
                self.assertEqual(folder, updated)

                result = client.post('/api/analyze', data={
                    'file': (io.BytesIO(SAMPLE.read_bytes()), SAMPLE.name),
                })
                self.assertEqual(result.status_code, 200)
                self.assertEqual(lookup(client), [single, dict(
                    folder, estimated_deformation_pct=str(result.json['mean_pct']),
                )])

    def test_master_import_and_concurrent_writes(self):
        with TemporaryDirectory() as output:
            directory = Path(output)
            master = directory / MASTER_CSV
            master.write_text(
                'date,estimated_deformation_pct,file_name,file_path\n'
                '2026-11-28,39.0,500x-old.tif,SEM/500x-old.tif\n',
                encoding='utf-8-sig',
            )

            def add_prediction(index):
                path = f'SEM/500x-{index}.tif'
                publish_master(directory, [{
                    'relative_path': path, 'file_name': Path(path).name,
                    'scanned_at_utc': '2026-12-01T00:00:00+00:00',
                    'estimated_deformation_pct': 45.1,
                }])

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(add_prediction, range(12)))
            with master.open(encoding='utf-8-sig') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 13)
            self.assertEqual(len({row['file_path'] for row in rows}), 13)
            self.assertEqual(rows[-1]['file_name'], '500x-old.tif')


if __name__ == '__main__':
    unittest.main()
