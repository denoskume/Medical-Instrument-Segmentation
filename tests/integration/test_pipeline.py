"""Integration tests for metrics, mask encoding and acquisition processing."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.pipeline import run_pipeline
from fluoroscopy.reporting.export import write_binary_png


class RegressionTests(unittest.TestCase):
    """Exercise mask conventions and acquisition processing without patient data."""
    def test_metrics_and_binary_export(self):
        """Check foreground overlap and verify that PNG export preserves binary values."""
        prediction = np.array([[0, 0], [1, 1]], dtype=np.uint8)
        manual = np.array([[0, 1], [0, 1]], dtype=np.uint8)
        scores = measure_mask_errors(prediction, manual)
        self.assertEqual(scores['SAD'], 2)
        self.assertEqual(scores['Dice'], .5)
        self.assertAlmostEqual(scores['IoU'], 1/3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'mask.png'
            write_binary_png(path, prediction)
            np.testing.assert_array_equal(np.rint(255*plt.imread(path)).astype(np.uint8), prediction)

    def test_full_pipeline_synthetic(self):
        """Process a temporary acquisition and check the resulting artifacts."""
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path = root / 'catheter.zip'
            def encoded(array, fmt):
                """Encode one synthetic array in memory for the acquisition archive."""
                buffer = BytesIO()
                Image.fromarray(array).save(buffer, format=fmt)
                return buffer.getvalue()
            numbers = tuple(range(201, 261, 10))
            with ZipFile(archive_path, 'w') as archive:
                for i, number in enumerate(numbers):
                    image = rng.integers(80, 210, size=(48, 48), dtype=np.uint8)
                    x = 14 + i
                    image[7:47, x:x+2] = 15
                    guide = np.full(image.shape, 255, dtype=np.uint8)
                    guide[7:47, x] = 0
                    cath = np.full(image.shape, 255, dtype=np.uint8)
                    archive.writestr(f'catheter/frame_{number}.png', encoded(image, 'PNG'))
                    archive.writestr(f'catheter/{number}_GuideWire.tiff', encoded(guide, 'TIFF'))
                    archive.writestr(f'catheter/{number}_MicroCath.tiff', encoded(cath, 'TIFF'))
            out = root / 'outputs'
            results = run_pipeline(archive_path, out)
            self.assertEqual(len(results), len(numbers))
            self.assertEqual(json.loads((out / 'reports/run_status.json').read_text())['state'], 'complete')
            manifest = json.loads((out / 'review/run_manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['frame_numbers'], list(numbers))
            self.assertEqual(manifest['input_sha256'], hashlib.sha256(archive_path.read_bytes()).hexdigest())
            for fold in manifest['validation_folds']:
                for test in fold['test_frames']:
                    self.assertTrue(all(abs(test-train)>10 for train in fold['training_frames']))
            for number in numbers:
                path = out / 'masks' / f'mask_{number}.png'
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest['mask_sha256'][path.name])
                self.assertTrue(np.isin(np.rint(255*plt.imread(path)), [0,1]).all())
            for file in ['frame_comparison.csv', 'trial_metrics.csv', 'frame_metrics.csv', 'sequence_metrics.csv', 'review/index.html', 'review/reader_template.csv', 'data_audit.csv', 'trial_frame_metrics.csv', 'span_analysis.csv', 'structural_metrics.csv', 'paired_method_analysis.csv', 'validation_folds.csv', 'feature_catalog.csv']:
                self.assertTrue((out / (file if "/" in file else f"tables/{file}")).is_file(), file)
            self.assertEqual(len(list((out / 'figures').glob('trial_*.png'))), 8)


if __name__ == '__main__':
    unittest.main()
