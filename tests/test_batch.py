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
from spire.inference.batch import detect_magnification, sem_metadata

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
                        rows = list(csv.DictReader(io.StringIO(download.data.decode('utf-8-sig'))))
        predicted, = [row for row in rows if row['status'] == 'predicted']
        self.assertEqual(predicted['relative_path'], 'station/station.tif')
        self.assertEqual(float(predicted['magnification_x']), 500.0)
        self.assertEqual(float(predicted['overlay_threshold']), 0.65)
        self.assertAlmostEqual(sum(float(predicted[key]) for key in
                                   ('estimated_deformation_pct', 'estimated_original_pct')), 100.0)

    def test_browser_folder_exports_without_server_folder_config(self):
        with TemporaryDirectory() as temp, patch.dict(
                app.config, SPIRE_BATCH_ROOT=None, SPIRE_BATCH_OUTPUT=temp):
            with app.test_client() as client:
                self.assertIn(b'webkitdirectory', client.get('/').data)
                started = client.post('/api/batches/browser', json={
                    'total': 2, 'threshold': '0.65', 'caption_ocr': False, 'predictions_only': True,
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
                    (row,) = csv.DictReader(io.StringIO(response.data.decode('utf-8-sig')))
                self.assertEqual(row['relative_path'], 'SEM/station/original.tif')
                self.assertEqual(row['source_path'], '')
                self.assertEqual(float(row['overlay_threshold']), 0.65)


if __name__ == '__main__':
    unittest.main()
