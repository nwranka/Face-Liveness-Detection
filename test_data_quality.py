"""Phase 1 tests use only NumPy and temporary files."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src import simulation_v2 as v2
from src.audit_dataset import edge_features, edge_probe
from src.data_checks import verify_media
from src.generate_synthetic_dataset import _make_subject_profiles
from src.protocol import GRANDTEST, validate_protocol


class TestSimulation(unittest.TestCase):
    def test_plan(self):
        people, total = defaultdict(set), Counter()
        rows = []
        for split, category, i, person in v2.plan():
            people[split].add(person.subject_id)
            total[category] += 1
            key = f"{split}/{category}/{i}"
            rows.append(dict(video_id=key, path=key, subject_id=person.subject_id,
                             split=split, category=category))
        counts = validate_protocol(v2.VERSION, rows, [r["path"] for r in rows]*5, 5)
        self.assertEqual(len(rows), 1679)
        self.assertEqual(len(set.union(*people.values())), 72)
        self.assertEqual([total[c] for c in v2.CATEGORIES], [347,200,348,137,379,71,122,75])
        for split, (live, attack) in GRANDTEST.items():
            self.assertEqual((counts[split]["live"], counts[split]["attack"]), (live, attack))
            self.assertEqual(len(people[split]), 24)
        old = _make_subject_profiles(72, np.random.default_rng(42))
        self.assertFalse({p.skin_rgb for p in old} & {p.skin_rgb for *_, p in v2.plan()})

    def test_camera_is_shared(self):
        subject = next(v2.plan())[-1]
        live = v2.render_clip(subject, "bona_fide", 2, 42)
        np.testing.assert_array_equal(live, v2.render_clip(subject, "bona_fide", 2, 42))
        for category in v2.CATEGORIES[1:]:
            variant = v2.render_clip(subject, category, 2, 42)
            np.testing.assert_array_equal(live[:, :, :12], variant[:, :, :12])
            np.testing.assert_array_equal(live[:, :, -12:], variant[:, :, -12:])
            self.assertFalse(np.array_equal(live, variant))
        self.assertFalse(np.array_equal(live[:, :, :12],
                                        v2.render_clip(subject, "bona_fide", 2, 43)[:, :, :12]))

    def test_probe(self):
        clip = np.zeros((2,112,112,3), dtype=np.uint8)
        original = edge_features(clip)
        clip[:, :, 12:-12] = 255
        np.testing.assert_array_equal(original, edge_features(clip))
        with self.assertRaises(ValueError):
            edge_probe([("test", "print", clip)])

    def test_clip_format(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"demo.npy"
            np.save(path, np.zeros((2,112,112,3), dtype=np.uint8))
            self.assertEqual(len(v2.load_clip(path)), 2)
            np.save(path, np.zeros((2,112,112,3), dtype=float))
            with self.assertRaises(ValueError):
                v2.load_clip(path)


class TestProvenance(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for i, split in enumerate(("train", "val")):
            path = self.root / f"{i}.jpg"
            path.write_bytes(bytes([i]))
            self.rows.append(dict(path=path.name, subject_id=str(i), split=split,
                                  category="print", label="0"))

    def check(self):
        return verify_media(self.root, self.rows, "augmented")

    def test_copy_and_changes(self):
        original = self.check()
        (self.root/"1.jpg").write_bytes(b"modified")
        self.assertNotEqual(original, self.check())
        self.rows[1]["sha256"] = hashlib.sha256(bytes([1])).hexdigest()
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.check()
        (self.root/"1.jpg").write_bytes(bytes([0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.check()

    def test_linked_media(self):
        for field in ["parent_id", "instrument_id"]:
            for row in self.rows:
                row[field] = "shared"
            with self.assertRaises(ValueError):
                self.check()
            for row in self.rows:
                row.pop(field)

    def test_derivatives_only_in_training(self):
        for row in self.rows:
            row.update(parent_id="source", subject_id="one", split="train")
        self.check()
        for row in self.rows:
            row["split"] = "val"
        with self.assertRaisesRegex(ValueError, "one original"):
            self.check()

    def test_identity_assignment(self):
        with self.assertRaisesRegex(ValueError, "assignment"):
            verify_media(self.root, self.rows, v2.VERSION)

    def test_outside_data_root(self):
        self.rows[0]["path"] = "../outside.jpg"
        with self.assertRaises(ValueError):
            self.check()
