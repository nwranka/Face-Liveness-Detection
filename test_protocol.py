"""Fast protocol tests. No downloaded data or GPU required."""
import unittest
from types import SimpleNamespace

import numpy as np

from src.metrics import (MASK_TYPES, compute_all_pad_metrics, error_examples,
                         presentation_scores, validation_operating_point)
from src.protocol import SIMULATION, SPLITS, validate_protocol


def examples():
    return dict(video_ids=["a", "b", "a", "c", "d", "e", "e"],
                labels=[1, 1, 1, 0, 0, 0, 0],
                scores=[0.1, 0.7, 0.7, 0.5, 0.9, 0.2, 0.6],
                categories=["bona_fide", "bona_fide", "bona_fide", "rigidmask",
                            "papermask", "flexiblemask", "flexiblemask"])


class TestScores(unittest.TestCase):
    def test_epoch_selection_uses_clip_means(self):
        cfg = SimpleNamespace(threshold_grid_points=101, threshold_min=0, threshold_max=1,
                              mask_3d_categories=MASK_TYPES)
        preds = examples()
        ids, labels, scores, cats = presentation_scores(preds)
        self.assertEqual(ids, list("abcde"))
        np.testing.assert_allclose(scores, [0.4, 0.7, 0.5, 0.9, 0.4])
        tau, summary, sweep, detailed = validation_operating_point(preds, cfg)
        self.assertEqual(detailed["n_total"], 5)
        self.assertEqual(summary["acer"], min(sweep["acer"]))
        self.assertEqual(detailed, compute_all_pad_metrics(labels, scores, cats, tau))
        doubled = {k: v + v for k, v in preds.items()}
        self.assertEqual(validation_operating_point(doubled, cfg)[0], tau)

    def test_boundary_and_mask_definitions(self):
        _, labels, scores, cats = presentation_scores(examples())
        result = compute_all_pad_metrics(labels, scores, cats, 0.5)
        self.assertEqual(result["apcer_3d"], 1 / 2)
        self.assertEqual(result["masks_including_paper"]["apcer"], 2 / 3)
        self.assertEqual(result["per_category"]["papermask"]["apcer"], 1)
        self.assertEqual(result["bpcer"], 0.5)
        self.assertEqual(result["apcer"], 2 / 3)

    def test_gallery_uses_unique_clips_and_marks_fillers(self):
        groups, totals = error_examples(examples(), 0.5)
        for key, group in groups.items():
            self.assertEqual(totals[key], 1)
            self.assertEqual([item["is_error"] for item in group], [True, False])
            self.assertEqual(len(set(item["video_id"] for item in group)), 2)
        self.assertEqual(groups["mask_3d_accepted"][0]["video_id"], "c")
        self.assertAlmostEqual(groups["bona_fide_rejected"][0]["score"], 0.4)

    def test_invalid_predictions(self):
        for key, value in [("labels", 0), ("categories", "print"), ("scores", np.nan)]:
            preds = examples()
            preds[key][0] = value
            with self.assertRaises(ValueError):
                presentation_scores(preds)
        preds = examples()
        preds["video_ids"].pop()
        with self.assertRaises(ValueError):
            presentation_scores(preds)


class TestSplits(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for split in SPLITS:
            for category in ["bona_fide", "rigidmask"]:
                clip = split + category
                self.rows.append(dict(split=split, subject_id=split, category=category,
                                      video_id=clip, path=clip))
        self.ids = [r["video_id"] for r in self.rows]

    def test_sources_have_distinct_rules(self):
        self.assertEqual(validate_protocol("augmented", self.rows, self.ids, 5)["val"]["live"], 1)
        for source in ("simulation", "wmca"):
            with self.assertRaises(ValueError):
                validate_protocol(source, self.rows, self.ids, 5)

    def test_missing_and_reused_clips(self):
        with self.assertRaises(ValueError):
            validate_protocol("augmented", self.rows, self.ids[:-1], 5)
        self.rows[2]["path"] = self.rows[1]["path"]
        with self.assertRaises(ValueError):
            validate_protocol("augmented", self.rows, self.ids, 5)

    def test_identity_overlap(self):
        self.rows[-1]["subject_id"] = "train"
        with self.assertRaises(ValueError):
            validate_protocol("augmented", self.rows, self.ids, 5)

    def test_simulation_counts(self):
        rows = []
        for split in SPLITS:
            for cat, count in SIMULATION.items():
                for i in range(count):
                    vid = f"{split}/{cat}/{i}"
                    rows.append(dict(split=split, category=cat, subject_id=f"{split}{i % 24}",
                                     path=vid, video_id=vid))
        ids = [row["video_id"] for row in rows] * 5
        self.assertEqual(len(ids), 3600)
        self.assertEqual(validate_protocol("simulation", rows, ids, 5)["test"]["attack"], 180)
