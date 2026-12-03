import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from app import app
from predict import DEFAULT_MODEL, analyze_image, load_image, load_model, overlay
from spire.inference.texture import interpolate_patches, LLPModel

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'data' / 'samples' / 'SP Over NB 05-01-26 Stn-2-3.tif'


class PredictionTests(unittest.TestCase):
    def test_grid_uses_window_centers_with_odd_dimensions(self):
        scores = np.tile(np.array([0.0, 1.0, 0.0]), (2, 1))
        ys = np.array([16, 32])
        xs = np.array([16, 32, 48])
        field = interpolate_patches(scores, ys, xs, (50, 67), smooth=0)
        peak = np.flatnonzero(field[22] == field[22].max())
        np.testing.assert_array_equal(peak, [31, 32])
        self.assertEqual(field[22, 31], 0.96875)
        self.assertEqual(field[22, -1], 0)

        legacy = cv2.resize(scores, (67, 50), interpolation=cv2.INTER_LINEAR)
        self.assertEqual(legacy[22].argmax(), 33)

    def test_sixteen_bit_loading_preserves_texture(self):
        pixels = np.tile(np.arange(64, dtype=np.uint16), (640, 1)) + 15_000
        with io.BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format='TIFF')
            buffer.seek(0)
            image = load_image(buffer)
        self.assertAlmostEqual(float(image.min()), 0)
        self.assertAlmostEqual(float(image.max()), 255)
        self.assertEqual(np.unique(image).size, 64)

    def test_app_matches_cli_pipeline_and_preserves_roi_geometry(self):
        model = load_model()
        image = load_image(SAMPLE)
        _, _, overlay, coverage, area = analyze_image(model, image, 0.65, True)
        with TemporaryDirectory() as output, patch.dict(app.config, SPIRE_BATCH_OUTPUT=output), SAMPLE.open('rb') as file:
            response = app.test_client().post(
                '/api/analyze', data={'file': (file, SAMPLE.name), 'thr': '0.65', 'swap': 'true'},
            )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['mean_pct'], round(coverage, 1))
        self.assertEqual(data['binary_pct'], round(area, 1))
        self.assertTrue(data['swapped'])
        for name in ('original_image', 'overlay_image', 'heatmap_image'):
            payload = base64.b64decode(data[name].split(',', 1)[1])
            with Image.open(io.BytesIO(payload)) as decoded:
                self.assertEqual(decoded.size, (1024, 640))
                if name == 'overlay_image':
                    np.testing.assert_array_equal(np.asarray(decoded), overlay)
        reference = analyze_image(model, image, 0.5)
        self.assertEqual(reference[3], coverage)
        self.assertGreaterEqual(reference[4], area)

    def test_web_assets_sample_and_historical_model_path(self):
        with app.test_client() as client:
            self.assertEqual(client.get('/').status_code, 200)
            with client.get('/static/images/spire_icon.png') as icon:
                self.assertEqual(icon.status_code, 200)
            with client.get(f'/api/sample/{SAMPLE.name}') as sample:
                self.assertEqual(sample.status_code, 200)
                self.assertEqual(sample.data, SAMPLE.read_bytes())
        legacy_path = DEFAULT_MODEL.parent.with_name('model') / 'sp_model.pkl'
        self.assertIsInstance(load_model(legacy_path), LLPModel)

    def test_overlay_palette_and_swap(self):
        image = np.zeros((1, 4), dtype=np.uint8)
        scores = np.array([[0.8, 0.8, 0.2, 0.2]])
        default, coverage, area = overlay(image, scores, alpha=1)
        swapped, swapped_coverage, swapped_area = overlay(image, scores, alpha=1, swap=True)

        np.testing.assert_array_equal(default[0], [[0, 200, 0], [0, 200, 0], [255, 255, 0], [255, 0, 0]])
        np.testing.assert_array_equal(swapped[0], [[255, 0, 0], [255, 0, 0], [255, 255, 0], [0, 200, 0]])
        self.assertEqual((coverage, area), (swapped_coverage, swapped_area))

    def test_invalid_threshold_returns_client_error(self):
        response = app.test_client().post(
            '/api/analyze', data={'file': (io.BytesIO(b'invalid'), 'image.tif'), 'thr': 'nan'},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn('Threshold', response.get_json()['error'])


if __name__ == '__main__':
    unittest.main()
