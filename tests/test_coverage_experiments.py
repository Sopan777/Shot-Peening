import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from spire.training.benchmark_coverage import load_cohort, summarize
from spire.training.coverage_manifest import FIELDS, assign_groups, build_manifest
from spire.training.validate_overlay import mask_metrics


class ExperimentTests(unittest.TestCase):
    def test_manifest_excludes_conflicting_labels_until_reviewed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            archive = path / 'sem.zip'
            with ZipFile(archive, 'w') as file:
                file.writestr('scan/Specimen 01-02.TIF', b'fixture')
            first, second, reviewed = (path / name for name in ('a.csv', 'b.csv', 'reviewed.csv'))
            first.write_text('file,deformation_pct\nC:\\lab\\Specimen 01-02.TIF,80\n')
            second.write_text('file,deformation_pct\nSpecimen 01-02.TIF,90\n')
            reviewed.write_text('file,deformation_pct,label_scope,session\nSpecimen 01-02.TIF,85,image_roi,lab-1\n')
            rows, _ = build_manifest([archive], [first, second])
            self.assertEqual(rows[0]['status'], 'conflicting_labels')
            self.assertIsNone(rows[0]['deformation_pct'])
            rows, _ = build_manifest([archive], [first, second, reviewed])
            self.assertEqual(rows[0]['status'], 'verified')
            self.assertEqual(rows[0]['deformation_pct'], 85)
            self.assertEqual(rows[0]['session'], 'lab-1')

    def test_reserved_session_excludes_linked_historical_images(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = path / 'manifest.csv'
            archive = path / 'sem.zip'
            base = dict(archive=archive.name, deformation_pct=80)
            rows = [
                dict(base, image_id='held', session='new', specimen='a', status='verified', label_scope='image_roi'),
                dict(base, image_id='linked', session='old', specimen='a', status='matched'),
                dict(base, image_id='duplicate', session='other', fingerprint='same', status='matched'),
                dict(base, image_id='bridge', session='old', fingerprint='same', status='unlabeled'),
                dict(base, image_id='train', session='train', status='matched'),
            ]
            with manifest.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            self.assertEqual(len(set(assign_groups(rows)[:4])), 1)
            kept, _, _, _, test = load_cohort(manifest, [archive], {'new'})
            self.assertEqual([row['image_id'] for row in kept], ['held', 'train'])
            self.assertEqual(test.tolist(), [True, False])

    def test_threshold_metrics_use_lab_pass_definition(self):
        result = summarize(np.array([79, 80, 95]), np.array([80, 79, 90]), np.arange(3), threshold=80)
        self.assertEqual(result['near_threshold']['false_passes'], 1)
        self.assertEqual(result['near_threshold']['false_failures'], 1)
        self.assertEqual(result['95_to_100']['bias_pp'], -5)
        self.assertIsNone(result['below_50']['mae_pp'])

    def test_overlay_metrics_detect_misplaced_deformation_at_equal_area(self):
        predicted = np.array([[True, True, False, False]])
        reference = np.array([[False, False, True, True]])
        self.assertEqual(mask_metrics(predicted, reference), (0, 0, 0, 0))


if __name__ == '__main__':
    unittest.main()
