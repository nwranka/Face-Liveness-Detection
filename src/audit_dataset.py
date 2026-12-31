"""Measure label information away from the face. No test predictions or test previews."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src import generate_synthetic_dataset as pilot
from src import simulation_v2 as v2
from src.data_checks import verify_media
from src.protocol import validate_protocol


def pilot_clips():
    rng = np.random.default_rng(42)
    people = pilot._make_subject_profiles(72, rng)
    for offset, split in [(0, "train"), (24, "val")]:
        for category, count in pilot.VIDEOS_PER_SPLIT.items():
            for i in range(count):
                person = people[offset + i % 24]
                yield split, category, pilot.render_pilot_clip(person, category, v2.X, v2.Y, 5, rng)


def edge_features(clip):
    """Summarize the outer 12 columns per side. Never difference across the centre seam."""
    strips = np.stack([clip[:, :, :12], clip[:, :, -12:]]).astype(np.float32)/255
    features = [strips.mean((0, 1, 2, 3)), strips.std((0, 1, 2, 3))]
    for axis in (2, 3):
        features.append(np.abs(np.diff(strips, axis=axis)).mean((0, 1, 2, 3)))
    return np.concatenate(features)


def edge_probe(clips):
    """Class-balanced ridge regression. Estimate all parameters on train only."""
    features = {"train": [], "val": []}
    labels = {"train": [], "val": []}
    for split, category, clip in clips:
        if split not in features:
            raise ValueError("The audit only accepts train and validation clips")
        features[split].append(edge_features(clip))
        labels[split].append(category == "bona_fide")
    x, val = (np.asarray(features[s], dtype=float) for s in ("train", "val"))
    y, live = (np.asarray(labels[s]) for s in ("train", "val"))
    mu, scale = x.mean(0), x.std(0).clip(min=1e-6)
    def design(a):
        return np.column_stack([(a-mu)/scale, np.ones(len(a))])
    x = design(x)
    weights = .5 / np.where(y, y.sum(), (~y).sum())
    penalty = np.eye(x.shape[1]) * .01
    penalty[-1, -1] = 0
    xtw = x.T*weights
    beta = np.linalg.solve(xtw@x + penalty, xtw@(2*y.astype(float)-1))
    accepted = design(val)@beta >= 0
    return dict(train=len(y), validation=len(live), live_correct=int(accepted[live].sum()),
                live=int(live.sum()), attack_correct=int((~accepted[~live]).sum()),
                attack=int((~live).sum()), balanced_accuracy=float(
                    (accepted[live].mean() + (~accepted[~live]).mean()) / 2))


def pilot_sensitivity(predict, threshold):
    """Compare the original pilot with matched-width replacements using training donors."""
    donors = {cat: [] for cat in pilot.VIDEOS_PER_SPLIT}
    changed = {"opposite_class": 0, "same_category": 0}
    n = errors = 0
    seen = dict.fromkeys(donors, 0)
    for split, cat, clip in pilot_clips():
        if split == "train":
            donors[cat].append(clip)
            continue
        accepted = predict(clip) >= threshold
        errors += int(accepted != (cat == "bona_fide"))
        n += 1
        opposite = "replay" if cat == "bona_fide" else "bona_fide"
        for key, group in [("opposite_class", opposite), ("same_category", cat)]:
            donor = donors[group][seen[cat] % len(donors[group])]
            modified = clip.copy()
            modified[:, :, :12] = donor[:, :, :12]
            modified[:, :, -12:] = donor[:, :, -12:]
            changed[key] += int((predict(modified) >= threshold) != accepted)
        seen[cat] += 1
    return dict(validation=n, original_errors=errors, changed_decisions=changed)


def audit(root):
    root = Path(root)
    with (root/"protocol.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    sha = verify_media(root, rows, v2.VERSION)
    videos, ids = [], []
    for row in rows:
        path = root / row["path"]
        videos.append(dict(row, video_id=row["path"], path=path))
        ids.extend([row["path"]] * len(v2.load_clip(path)))
    counts = validate_protocol(v2.VERSION, videos, ids, 5)
    dev = ((r["split"], r["category"], v2.load_clip(root/r["path"]))
           for r in rows if r["split"] in ("train", "val"))
    return dict(media_sha256=sha, clip_counts=counts, frames=len(ids),
                pilot_edges=edge_probe(pilot_clips()), v2_edges=edge_probe(dev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/simulation_v2")
    parser.add_argument("--pilot-checkpoint", help="Optional original pilot-video-01 checkpoint")
    args = parser.parse_args()
    report = audit(args.data_root)
    if args.pilot_checkpoint:
        import torch
        from src.train import load_frozen_checkpoint
        model, tau, ckpt = load_frozen_checkpoint(args.pilot_checkpoint, torch.device("cpu"))
        protocol = ckpt["protocol_info"]
        if (protocol["dataset_source"] != "Procedural RGB simulation" or
                protocol["seed"] != 42 or protocol["frames_per_video"] != 5):
            raise ValueError("This diagnostic requires the five-frame seed 42 pilot")

        @torch.inference_mode()
        def predict(clip):
            batch = torch.from_numpy(clip).permute(0, 3, 1, 2).float()/255
            return model(batch).mean().item()

        report["pilot_sensitivity"] = pilot_sensitivity(predict, tau)
    print(json.dumps(report, indent=2))
