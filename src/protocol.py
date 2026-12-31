"""Presentation-level checks shared by all data sources."""
from collections import Counter
from pathlib import Path

from src.simulation_v2 import COUNTS, VERSION

SPLITS = ("train", "val", "test")
GRANDTEST = {"train": (124, 441), "val": (108, 449), "test": (115, 442)}
SIMULATION = {"bona_fide": 60, "print": 30, "replay": 42, "rigidmask": 20,
              "flexiblemask": 42, "papermask": 14, "fakehead": 18, "glasses": 14}


def validate_protocol(source, videos, frame_ids, frames_per_video):
    """Check unique files, split ownership, complete clip coverage and class counts."""
    if source not in {"simulation", VERSION, "augmented", "wmca"}:
        raise ValueError("Unknown dataset")
    clips = set()
    paths = set()
    owners = {}
    categories = {split: Counter() for split in SPLITS}
    frame_counts = Counter(frame_ids)
    for row in videos:
        split, subject = row["split"], str(row["subject_id"]).strip()
        clip, path = row["video_id"], Path(row["path"]).resolve()
        if split not in SPLITS or not subject or subject.lower() in {"nan", "none"}:
            raise ValueError("Missing identity or invalid split")
        if owners.setdefault(subject, split) != split:
            raise ValueError("Subject shared across splits")
        if clip in clips or path in paths:
            raise ValueError(f"Duplicate presentation or media path for {clip}")
        clips.add(clip)
        paths.add(path)
        if frame_counts[clip] < 1 or (source in {"simulation", VERSION} and frame_counts[clip] != frames_per_video):
            raise ValueError(f"Unexpected frame count for {clip}")
        categories[split][row["category"]] += 1
    if set(frame_counts) != clips:
        raise ValueError("Unmatched frame IDs")
    counts = {}
    for split, cats in categories.items():
        live = cats["bona_fide"]
        attacks = sum(cats.values()) - live
        if min(live, attacks) == 0 or not (cats["rigidmask"] + cats["flexiblemask"]):
            raise ValueError(f"{split} needs live and 3D-mask presentations")
        if source == "wmca" and (live, attacks) != GRANDTEST[split]:
            raise ValueError(f"Unexpected WMCA grandtest counts in {split}")
        if source == "simulation" and (cats != SIMULATION or list(owners.values()).count(split) != 24):
            raise ValueError(f"Unexpected simulation protocol in {split}")
        if source == VERSION and (cats != COUNTS[split] or list(owners.values()).count(split) != 24):
            raise ValueError(f"Unexpected second simulation counts in {split}")
        counts[split] = {"live": live, "attack": attacks, "categories": dict(cats)}
    return counts
