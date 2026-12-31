"""Prepare and verify private CelebA-Spoof image data. No model or GPU required."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import tempfile

import numpy as np
from PIL import Image, UnidentifiedImageError
from tqdm.auto import tqdm

from src.celeba_source import release

SPLITS = ("train", "val", "test")
TYPES = ("bona_fide", "print", "print", "print", "paper_cut", "paper_cut", "paper_cut",
         "replay", "replay", "replay", "mask3d")
SIZE = 112
STRIDE = SIZE * SIZE * 3
DEFAULT = "data/celeba_prepared"
PROTOCOL = "celeba_intra_image_v1"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate annotation key")
    return result


class ReplayInLiveFolder(ValueError):
    """The release has some type-7 training attacks filed under live."""

    def __init__(self, path):
        self.path = path
        super().__init__(f"Type-7 replay in a live training folder: {path}. "
                         "Review the audit before enabling training exclusions.")


def annotation(name, attrs):
    """Cross-check the source label, type and path before reversing the binary convention."""
    name = name.replace(chr(92), "/").removeprefix("./").removeprefix("CelebA_Spoof/")
    path = PurePosixPath(name)
    if (len(path.parts) != 5 or path.parts[0] != "Data" or ".." in path.parts
            or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            or path.parts[1] not in {"train", "test", "val", "validation", "dev"}
            or not path.parts[2].isascii() or not path.parts[2].isdigit()):
        raise ValueError(f"Unexpected CelebA-Spoof path {name!r}")
    if not isinstance(attrs, list) or len(attrs) != 44:
        raise ValueError("Need all 44 entries from the official JSON, including spoof type")
    kind, attack = attrs[40], attrs[43]
    if (path.parts[1] == "train" and path.parts[3] == "live"
            and type(kind) is int and kind == 7 and type(attack) is int and attack == 1):
        raise ReplayInLiveFolder(path.as_posix())
    if (type(kind) is not int or not 0 <= kind < len(TYPES) or type(attack) is not int
            or attack != int(kind != 0) or path.parts[3] != ("spoof" if attack else "live")):
        raise ValueError(f"Inconsistent or unknown labels for {name}")
    return path.as_posix(), str(int(path.parts[2])), kind, 1 - attack


def annotations(read, exclude_flagged):
    labels, seen, hashes, excluded = [], set(), {}, []
    subjects = {s: set() for s in SPLITS}
    source_counts = {}
    for key in ("train", "val", "validation", "dev", "test"):
        filename = f"metas/intra_test/{key}_label.json"
        try:
            raw = read(filename)
        except FileNotFoundError:
            if key in ("train", "test"):
                raise
            continue
        split = key if key in ("train", "test") else "val"
        if split in hashes:
            raise ValueError("Ambiguous validation split")
        hashes[split] = hashlib.sha256(raw).hexdigest()
        records = json.loads(raw, object_pairs_hook=unique_keys)
        del raw
        if not isinstance(records, dict) or not records:
            raise ValueError(f"Empty or malformed {filename}")
        source_counts[split] = len(records)
        for name, attrs in records.items():
            try:
                path, uid, kind, live = annotation(name, attrs)
            except ReplayInLiveFolder as error:
                if not exclude_flagged or split != "train":
                    raise
                path = error.path
                if path in seen:
                    raise ValueError("Duplicate source path")
                seen.add(path)
                excluded.append(("train", path, 7, "replay_in_live_folder"))
                continue
            if path in seen:
                raise ValueError("Duplicate source path")
            if path.split("/")[1] not in ({"val", "validation", "dev"} if split == "val" else {split}):
                raise ValueError("Image path disagrees with its source partition")
            seen.add(path)
            subjects[split].add(uid)
            labels.append((split, path, uid, kind, live))
        del records
    shared = subjects["train"] & subjects["test"]
    if (shared and not exclude_flagged) or subjects["val"] & (subjects["train"] | subjects["test"]):
        raise ValueError("Source subject occurs in multiple splits")
    if shared:
        # Keep every test assignment and remove shared subjects before selecting validation.
        excluded.extend(("train", path, kind, "test_subject_in_train")
                        for split, path, uid, kind, _ in labels if split == "train" and uid in shared)
        labels = [row for row in labels if row[0] != "train" or row[2] not in shared]
    rule = "official validation"
    if "val" not in hashes:
        # Use a fixed ordering independent of model seed, image count and test outcomes.
        eligible = sorted(subjects["train"] - shared,
                          key=lambda uid: hashlib.sha256(("celeba-v1/"+uid).encode()).digest())
        if len(eligible) < 2:
            raise ValueError("Need distinct training subjects for validation")
        held = set(eligible[:max(1, round(len(eligible)/8))])
        labels = [("val" if uid in held else split, path, uid, kind, live)
                  for split, path, uid, kind, live in labels]
        rule = "fixed 1/8 of training identities by SHA-256 of celeba-v1/<numeric ID>"
    report = dict(protocol=PROTOCOL, validation=rule, annotations_sha256=hashes,
                  source_counts=source_counts, shared_subjects=len(shared),
                  annotation_policy="exclude_flagged_train" if exclude_flagged else "strict",
                  annotation_exclusions=dict(Counter(row[-1] for row in excluded)),
                  annotated=summarize(labels))
    return labels, excluded, report


def crop_image(raw, box):
    """Convert a 224-reference x,y,w,h box into a clipped, resized RGB crop."""
    values = box.decode("utf-8-sig").split()
    if len(values) < 4:
        raise ValueError("Missing face box")
    x, y, w, h = map(float, values[:4])
    if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
        raise ValueError("Invalid face box")
    with Image.open(BytesIO(raw)) as image:
        sx, sy = image.width/224, image.height/224
        left, top = max(0, int(x*sx)), max(0, int(y*sy))
        right, bottom = min(image.width, int((x+w)*sx)), min(image.height, int((y+h)*sy))
        if right <= left or bottom <= top:
            raise ValueError("Box outside image")
        return image.crop((left, top, right, bottom)).convert("RGB").resize(
            (SIZE, SIZE), Image.Resampling.BILINEAR).tobytes()


def summarize(labels):
    counts = {s: Counter() for s in SPLITS}
    people = {s: set() for s in SPLITS}
    masks = {s: set() for s in SPLITS}
    for split, _, uid, kind, _ in labels:
        counts[split][TYPES[kind]] += 1
        people[split].add(uid)
        if kind == 10:
            masks[split].add(uid)
    return {s: dict(images=sum(counts[s].values()), categories=dict(counts[s]),
                    subjects=len(people[s]), mask_subjects=len(masks[s])) for s in SPLITS}


def check_coverage(summary):
    for split, values in summary.items():
        cats = values["categories"]
        if not cats.get("bona_fide") or values["images"] <= cats["bona_fide"]:
            raise ValueError(f"Missing live or attack examples in {split}")
    for cat in ("mask3d", "print", "replay"):
        if not summary["test"]["categories"].get(cat):
            raise ValueError(f"No {cat} examples in the released test split for RQ2")


def convert(read, labels, folder, excluded, quarantine=False):
    """Identify conflicts before finalizing any crop, including the first occurrence."""
    pending = []
    development, test = {}, {}
    with ExitStack() as stack:
        outputs = {s: stack.enter_context((folder/f"{s}.rgb").open("xb")) for s in SPLITS}
        for row in tqdm(labels, desc="Checking face crops", disable=len(labels) < 1000):
            split, name, uid, kind, live = row
            reason = None
            try:
                raw = read(name)
            except FileNotFoundError:
                if split != "test":
                    raise
                reason = "missing_test_image"
            if not reason:
                try:
                    pixels = crop_image(raw, read(name.rsplit(".", 1)[0]+"_BB.txt"))
                except (FileNotFoundError, ValueError, UnidentifiedImageError, OverflowError):
                    reason = "unusable_box_or_image"
            if reason:
                excluded.append((split, name, kind, reason))
                continue
            digest = hashlib.sha256(pixels).digest()
            owners = test if split == "test" else development
            owner = (split, uid, kind)
            if owners.setdefault(digest, owner) != owner:
                owners[digest] = None  # every copy in this group is ambiguous
            outputs[split].write(pixels)
            pending.append((row, digest))

    if not quarantine and (None in test.values() or None in development.values()
                           or not test.keys().isdisjoint(development)):
        raise ValueError("Duplicate face crop across identities, categories or splits")

    # Keep a unique test assignment in preference to any development copies.
    # Compact the temporary files in place. The writer never passes the reader.
    accepted, kept = [], set()
    with ExitStack() as stack:
        sources = {s: stack.enter_context((folder/f"{s}.rgb").open("rb")) for s in SPLITS}
        outputs = {s: stack.enter_context((folder/f"{s}.rgb").open("r+b")) for s in SPLITS}
        writer = csv.writer(stack.enter_context((folder/"protocol.csv").open("x", newline="")))
        writer.writerow(["split", "video_id", "subject_id", "type_id", "category", "binary_label", "frame_idx"])
        for row, digest in pending:
            split, name, uid, kind, live = row
            pixels = sources[split].read(STRIDE)
            if len(pixels) != STRIDE:
                raise ValueError("Truncated temporary crop")
            owners = test if split == "test" else development
            if split != "test" and digest in test:
                reason = "matches_test_crop"
            elif owners[digest] is None:
                reason = "conflicting_crop"
            elif digest in kept:
                reason = "duplicate_crop"
            else:
                kept.add(digest)
                output = outputs[split]
                writer.writerow((split, name, uid, kind, TYPES[kind], live, output.tell()//STRIDE))
                output.write(pixels)
                accepted.append(row)
                continue
            excluded.append((split, name, kind, reason))
        for output in outputs.values():
            output.truncate()
    rejected = defaultdict(Counter)
    with (folder/"excluded.csv").open("x", newline="") as file:
        log = csv.writer(file)
        log.writerow(["split", "path", "type_id", "reason"])
        log.writerows(excluded)
    for split, _, _, reason in excluded:
        rejected[split][reason] += 1
    return summarize(accepted), dict(rejected)


def prepare_release(location, destination=DEFAULT, *, audit_only=False, exclude_flagged=False,
                    quarantine=False):
    dest = Path(destination).resolve()
    if not audit_only and dest.exists():
        raise FileExistsError("Use a new prepared directory or reuse the existing one")
    with release(location) as read:
        labels, excluded, report = annotations(read, exclude_flagged)
        report["crop_policy"] = "quarantine_conflicts" if quarantine else "strict"
        if audit_only:
            return report
        check_coverage(report["annotated"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            folder = Path(temp)/"prepared"
            folder.mkdir()
            report["usable"], report["exclusions"] = convert(read, labels, folder, excluded, quarantine)
            check_coverage(report["usable"])
            report["sha256"] = {p.name: checksum(p) for p in sorted(folder.iterdir())}
            (folder/"dataset_metadata.json").write_text(json.dumps(report, indent=2))
            folder.rename(dest)
        return report


def read_crop(path, index):
    with Path(path).open("rb") as file:
        file.seek(index*STRIDE)
        data = file.read(STRIDE)
    if len(data) != STRIDE:
        raise ValueError("Truncated RGB data")
    return np.frombuffer(data, dtype=np.uint8).reshape(SIZE, SIZE, 3).copy()


def load_prepared(root):
    """Verify content and image assignments before resuming any training or evaluation."""
    import pandas as pd
    root = Path(root).resolve()
    meta = root/"dataset_metadata.json"
    if not meta.is_file():
        raise FileNotFoundError(f"Prepare CelebA-Spoof first with python -m src.celeba_spoof RAW --out {root}")
    report = json.loads(meta.read_text())
    if report.get("protocol") != PROTOCOL:
        raise ValueError("Expected prepared CelebA-Spoof images")
    for name in ["protocol.csv", "excluded.csv", *(f"{s}.rgb" for s in SPLITS)]:
        path = root/name
        if not path.resolve().is_relative_to(root) or checksum(path) != report["sha256"][name]:
            raise ValueError(f"File integrity check failed for {name}")
    df = pd.read_csv(root/"protocol.csv", dtype={"subject_id": str}, keep_default_na=False)
    if (set(df.split) != set(SPLITS) or df.video_id.duplicated().any()
            or df.groupby("subject_id").split.nunique().max() != 1
            or not df.subject_id.str.fullmatch(r"0|[1-9][0-9]*").all()
            or not df.type_id.isin(range(11)).all()
            or not df.category.eq(df.type_id.map(dict(enumerate(TYPES)))).all()
            or not df.binary_label.eq(df.type_id.eq(0).astype(int)).all()):
        raise ValueError("Invalid CelebA-Spoof identities, categories or labels")
    for split in SPLITS:
        rows = df[df.split == split]
        if (not np.array_equal(rows.frame_idx, np.arange(len(rows)))
                or (root/f"{split}.rgb").stat().st_size != len(rows)*STRIDE
                or dict(rows.category.value_counts()) != report["usable"][split]["categories"]):
            raise ValueError("Image index or category counts differ from the prepared protocol")
    check_coverage(report["usable"])
    df["path"] = df.split.map({s: str(root/f"{s}.rgb") for s in SPLITS})
    df[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]] = -1
    return df, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", help="Extracted root, ZIP file or folder of 74 parts")
    parser.add_argument("--out", default=DEFAULT)
    parser.add_argument("--audit-only", action="store_true", help="Count annotations without reading images")
    parser.add_argument("--exclude-flagged-train", action="store_true",
                        help="Exclude type-7 attacks filed under live and test subjects from training")
    parser.add_argument("--quarantine-conflicts", action="store_true",
                        help="Exclude ambiguous crops and development copies of test images")
    args = parser.parse_args()
    print(json.dumps(prepare_release(args.raw, args.out, audit_only=args.audit_only,
                                     exclude_flagged=args.exclude_flagged_train,
                                     quarantine=args.quarantine_conflicts), indent=2))
