"""End-to-end pipeline checks with tiny temporary HDF5 fixtures, never study data."""
import contextlib
import csv
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the Colab/PyTorch environment")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.getenv("LIVENESS_TEST_CUDA") == "1":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Colab integration tests require a CUDA device")
            print("Integration tests on", torch.cuda.get_device_name())
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def test_temporary_run(self):
        import h5py
        import torch
        from src import run_pipeline as pipeline
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            rng = np.random.default_rng(9)
            with (root / "protocol.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["path", "split", "subject_id", "category", "label"])
                for split in ("train", "val", "test"):
                    for cat in ("bona_fide", "rigidmask", "papermask", "flexiblemask"):
                        name = f"{split}-{cat}.h5"
                        with h5py.File(root / name, "w") as media:
                            media["color"] = rng.integers(0, 256, (2, 112, 112, 3), dtype=np.uint8)
                        writer.writerow([name, split, split, cat, int(cat == "bona_fide")])

            data = pipeline.prepare("augmented", root, root / "run", max_epochs=1)
            cfg, frames, details = data
            pipeline.inspect(*data)
            pipeline.train(*data)
            self.assertFalse(cfg.metrics_path().exists())
            with self.assertRaises(FileExistsError):
                pipeline.train(*data)
            with self.assertRaises(ValueError):
                pipeline.evaluate(cfg, frames, {**details, "manifest_sha256": "different"})
            result = pipeline.evaluate(*data)
            report = result["payload"]
            self.assertEqual(report["validation_metrics_at_frozen_tau"]["n_total"], 4)
            self.assertEqual(report["test_metrics"]["n_total"], 4)
            self.assertEqual(report["test_metrics"]["n_3d_mask"], 2)
            self.assertEqual(report["test_metrics_frame_level"]["n_total"], 8)
            self.assertEqual(report["test_metrics"]["masks_including_paper"]["n_samples"], 3)
            self.assertTrue(Path(result["error_report"]["grid_image"]).exists())
            pipeline.print_metrics_table(cfg.metrics_path())
            with self.assertRaises(RuntimeError):
                pipeline.evaluate(*data)

    def test_celeba_image_workflow(self):
        import torch
        from src import run_pipeline as pipeline
        from src.celeba_spoof import prepare_release
        from test_celeba_spoof import example_release
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            example_release(root/"raw")
            prepare_release(root/"raw", root/"packed")
            data = pipeline.prepare(data_root=root/"packed", run_dir=root/"run", max_epochs=1)
            pipeline.inspect(*data)
            history = pipeline.train(*data)
            self.assertEqual(history["threshold_unit"], "image")
            result = pipeline.evaluate(*data)
            self.assertEqual(result["error_report"]["unit"], "image")
            self.assertEqual(result["payload"]["test_metrics"]["n_3d_mask"], 1)
            self.assertNotIn("test_metrics_video_level_mean", result["payload"])
            with self.assertRaises(RuntimeError):
                pipeline.evaluate(*data)
