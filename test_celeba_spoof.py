"""Tiny in-memory colour patterns test the loader. No study images are used."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.celeba_spoof import (annotation, crop_image, load_prepared, prepare_release,
                              read_crop, TYPES)
from src.metrics import CELEBA_MASKS, compute_all_pad_metrics, error_examples


def example_release(root, validation=True):
    meta = root/"metas/intra_test"
    meta.mkdir(parents=True)
    for split, people in [("train", range(1, 9)), ("val", [9]), ("test", [10])]:
        if split == "val" and not validation:
            continue
        labels = {}
        for person in people:
            for kind in range(11):
                cls = "spoof" if kind else "live"
                path = Path("Data", split, str(person), cls, f"{kind}.png")
                dest = root/path
                dest.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (12, 8), (person, kind, 170)).save(dest)
                dest.with_name(f"{kind}_BB.txt").write_text("-5 0 225 224 0.99")
                labels[path.as_posix()] = [0]*40+[kind, 0, 0, int(kind != 0)]
        (meta/f"{split}_label.json").write_text(json.dumps(labels))


class TestCelebA(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.raw = self.folder/"CelebA_Spoof"
        self.out = self.folder/"ready"

    def test_mapping_and_crop(self):
        self.assertEqual(TYPES[0], "bona_fide")
        self.assertEqual(TYPES[1:4], ("print",)*3)
        self.assertEqual(TYPES[4:7], ("paper_cut",)*3)
        self.assertEqual(TYPES[7:10], ("replay",)*3)
        self.assertEqual(TYPES[10], "mask3d")
        example_release(self.raw)
        raw = (self.raw/"Data/train/1/live/0.png").read_bytes()
        self.assertEqual(len(crop_image(raw, b"-8 0 224 200 0.9")), 112*112*3)
        for box in (b"", b"0 0 0 0", b"230 1 33 2", b"nan 0 1 2"):
            with self.assertRaises(ValueError):
                crop_image(raw, box)

    def test_annotations_rejected(self):
        for path, attrs in [("Data/train/0001/live/a.png", [0]*40+[10,0,0,1]),
                            ("Data/train/1/spoof/a.png", [0]*40+[10,0,0,0]),
                            ("Data/train/1/spoof/a.png", [0]*40+[11,0,0,1]),
                            ("../train/1/spoof/a.png",[0]*40+[1,0,0,1]),
                            ("Data/train/1/live/a.png", [0]*43)]:
            with self.assertRaises(ValueError):
                annotation(path, attrs)

    def test_full_protocol_and_integrity(self):
        example_release(self.raw)
        report = prepare_release(self.raw, self.out)
        df, details = load_prepared(self.out)
        self.assertEqual(report, details)
        self.assertEqual(details["validation"], "official validation")
        self.assertEqual(len(df), 110)
        self.assertEqual(df.binary_label.sum(), 10)
        self.assertEqual(df.groupby("subject_id").split.nunique().max(), 1)
        for row in df.itertuples():
            crop = read_crop(row.path, row.frame_idx)
            self.assertEqual(crop.shape, (112,112,3))
            self.assertEqual(crop[0,0].tolist(), [int(row.subject_id), row.type_id, 170])
        with self.assertRaises(FileExistsError):
            prepare_release(self.raw, self.out)
        with (self.out/"train.rgb").open("r+b") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "integrity"):
            load_prepared(self.out)

    def test_training_only_holdout_and_zip_parts(self):
        example_release(self.raw, validation=False)
        zip_path = self.folder/"input.zip"
        with ZipFile(zip_path, "w") as bundle:
            for file in self.raw.rglob("*"):
                if file.is_file():
                    bundle.write(file, file.relative_to(self.folder))
        direct = prepare_release(zip_path, self.out, audit_only=True)
        self.assertFalse(self.out.exists())
        self.assertEqual([direct["annotated"][s]["subjects"] for s in ("train","val","test")], [7,1,1])
        parts = self.folder/"parts"
        parts.mkdir()
        raw = zip_path.read_bytes()
        step = len(raw)//74
        for i in range(74):
            (parts/f"CelebA_Spoof.zip.{i+1:03d}").write_bytes(raw[i*step:(i+1)*step if i<73 else None])
        prepared = prepare_release(parts, self.out)
        self.assertEqual(prepared["usable"], direct["annotated"])
        df, _ = load_prepared(self.out)
        self.assertEqual(set(df[df.split == "test"].subject_id), {"10"})
        (parts/"CelebA_Spoof.zip.074").unlink()
        with self.assertRaises(FileNotFoundError):
            prepare_release(parts, audit_only=True)

    def test_leakage(self):
        example_release(self.raw)
        path = self.raw/"metas/intra_test/test_label.json"
        path.write_text(path.read_text().replace("/test/10/", "/test/0001/"))
        with self.assertRaisesRegex(ValueError,"multiple splits"):
            prepare_release(self.raw, self.out)
        self.assertFalse(self.out.exists())

    def test_reviewed_training_exclusions_before_holdout(self):
        example_release(self.raw, validation=False)
        meta = self.raw/"metas/intra_test/train_label.json"
        rows = json.loads(meta.read_text())
        flagged = "Data/train/1/live/flagged.png"
        rows[flagged] = [0]*40 + [7,0,0,1]
        for kind in (0, 10):
            group = "spoof" if kind else "live"
            rows[f"Data/train/0010/{group}/{kind}.png"] = [0]*40+[kind,0,0,int(kind != 0)]
        meta.write_text(json.dumps(rows))
        with self.assertRaises(ValueError):
            prepare_release(self.raw, self.out, audit_only=True)
        audit = prepare_release(self.raw, self.out, audit_only=True, exclude_flagged=True)
        self.assertFalse(self.out.exists())
        self.assertEqual(audit["source_counts"], {"train": 91, "test": 11})
        self.assertEqual(audit["shared_subjects"], 1)
        self.assertEqual(audit["annotation_exclusions"],
                         {"replay_in_live_folder": 1, "test_subject_in_train": 2})
        report = prepare_release(self.raw, self.out, exclude_flagged=True)
        self.assertEqual(report["usable"], audit["annotated"])
        self.assertEqual(report["exclusions"]["train"], audit["annotation_exclusions"])
        with (self.out/"excluded.csv").open() as f:
            removed = list(csv.DictReader(f))
        self.assertEqual(len(removed), 3)
        self.assertTrue(all(row["split"] == "train" for row in removed))
        self.assertIn(flagged, [row["path"] for row in removed])
        df, _ = load_prepared(self.out)
        self.assertEqual(len(df), 99)
        self.assertEqual(set(df[df.subject_id == "10"].split), {"test"})
        self.assertEqual(set(df[df.split == "test"].video_id),
                         set(json.loads((meta.parent/"test_label.json").read_text())))
        self.assertEqual(json.loads(meta.read_text()), rows)

    def test_exclusions_do_not_relax_other_checks(self):
        example_release(self.raw)
        for split, path, kind in [
            ("test", "Data/test/10/live/other.png", 7),
            ("train", "Data/train/2/live/other.png", 8),
            ("train", "Data/test/10/spoof/other.png", 7),
            ("val", "Data/val/1/spoof/other.png", 7),
        ]:
            with self.subTest(split=split, path=path):
                meta = self.raw/f"metas/intra_test/{split}_label.json"
                original = meta.read_text()
                rows = json.loads(original)
                rows[path] = [0]*40 + [kind,0,0,1]
                meta.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):
                    prepare_release(self.raw, self.out, audit_only=True, exclude_flagged=True)
                meta.write_text(original)

    def test_quarantine_preserves_test_and_compacts_every_split(self):
        example_release(self.raw)
        def copy_image(source, target):
            (self.raw/"Data"/target).write_bytes((self.raw/"Data"/source).read_bytes())

        copy_image("train/1/spoof/7.png", "train/2/spoof/7.png")
        copy_image("train/1/spoof/7.png", "val/9/spoof/7.png")
        copy_image("test/10/spoof/8.png", "train/3/spoof/1.png")
        copy_image("test/10/spoof/2.png", "test/10/spoof/3.png")
        with self.assertRaisesRegex(ValueError, "Duplicate face crop"):
            prepare_release(self.raw, self.out)
        self.assertFalse(self.out.exists())
        report = prepare_release(self.raw, self.out, quarantine=True)
        self.assertEqual(report["exclusions"], {
            "train": {"conflicting_crop": 2, "matches_test_crop": 1},
            "val": {"conflicting_crop": 1}, "test": {"conflicting_crop": 2}})
        df, _ = load_prepared(self.out)
        self.assertIn("Data/test/10/spoof/8.png", set(df.video_id))
        self.assertEqual(len(df), 104)
        for row in df.itertuples():
            pixels = read_crop(row.path, row.frame_idx)
            self.assertEqual(pixels[0, 0].tolist(), [int(row.subject_id), row.type_id, 170])

    def test_identical_repeats_keep_one_crop(self):
        example_release(self.raw)
        path = self.raw/"Data/train/1/spoof"
        (path/"repeat.png").write_bytes((path/"7.png").read_bytes())
        (path/"repeat_BB.txt").write_bytes((path/"7_BB.txt").read_bytes())
        label = self.raw/"metas/intra_test/train_label.json"
        rows = json.loads(label.read_text())
        rows["Data/train/1/spoof/repeat.png"] = rows["Data/train/1/spoof/7.png"]
        label.write_text(json.dumps(rows))
        report = prepare_release(self.raw, self.out)
        self.assertEqual(report["exclusions"], {"train": {"duplicate_crop": 1}})
        self.assertEqual(len(load_prepared(self.out)[0]), 110)

    def test_exclusions_and_mask_coverage(self):
        example_release(self.raw)
        (self.raw/"Data/train/1/spoof/1_BB.txt").write_text("")
        (self.raw/"Data/test/10/spoof/4.png").unlink()
        report = prepare_release(self.raw, self.out)
        self.assertEqual(report["exclusions"]["train"]["unusable_box_or_image"], 1)
        self.assertEqual(report["exclusions"]["test"]["missing_test_image"], 1)
        (self.raw/"Data/test/10/spoof/10.png").unlink()
        with self.assertRaisesRegex(ValueError, "mask3d"):
            prepare_release(self.raw, self.folder/"missing")

    def test_metrics_and_gallery(self):
        preds = dict(video_ids=list("abcdef"), labels=[1,0,0,0,0,0],
                     categories=["bona_fide","mask3d","mask3d","paper_cut","print","replay"],
                     scores=[.3,.2,.8,.95,.1,.1])
        metrics = compute_all_pad_metrics(preds["labels"],preds["scores"],
                                          preds["categories"],.5,CELEBA_MASKS)
        self.assertEqual(metrics["apcer_3d"],.5)
        self.assertEqual(metrics["per_category"]["paper_cut"]["apcer"],1)
        self.assertEqual(metrics["apcer"],.4)
        self.assertIsNone(metrics["masks_including_paper"])
        groups, totals = error_examples(preds,.5)
        self.assertEqual(totals["mask_3d_accepted"],1)
        self.assertEqual(groups["mask_3d_accepted"][0]["video_id"], "c")
        preds["video_ids"][2] = "a"
        with self.assertRaises(ValueError):
            error_examples(preds,.5)
