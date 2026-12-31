"""A second classroom simulation. No WMCA media or physical mask measurements."""
from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from src.generate_synthetic_dataset import (
    IMG_SIZE, _apply_presentation_cues, _make_subject_profiles, _render_base_face,
)

VERSION = "simulation_v2"
# Separate from the training seed. Change neither the split nor the identities between models.
DATA_SEED = 20261231
# Our allocation matches the published WMCA margins, not its individual assignments.
# Columns are live, print, replay, rigid, flexible, paper, fake head, glasses.
CATEGORIES = ("bona_fide", "print", "replay", "rigidmask", "flexiblemask",
              "papermask", "fakehead", "glasses")
COUNTS = {
    "train": dict(zip(CATEGORIES, (124, 66, 115, 45, 126, 24, 40, 25))),
    "val":   dict(zip(CATEGORIES, (108, 68, 117, 46, 128, 24, 41, 25))),
    "test":  dict(zip(CATEGORIES, (115, 66, 116, 46, 125, 23, 41, 25))),
}
AXIS = np.linspace(-1, 1, IMG_SIZE, dtype=np.float32)
X, Y = np.meshgrid(AXIS, AXIS)


def plan():
    """Balance subjects within categories and randomize who gets the extra clips."""
    for part, (split, counts) in enumerate(COUNTS.items()):
        profiles = _make_subject_profiles(24, np.random.default_rng([DATA_SEED, part, 1]))
        rng = np.random.default_rng([DATA_SEED, part, 2])
        for category, count in counts.items():
            for index, person in enumerate(np.resize(rng.permutation(24), count)):
                uid = f"v2-{part * 24 + int(person) + 1:03d}"
                yield split, category, index, replace(profiles[person], subject_id=uid)


def render_clip(subject, category, frames, seed):
    """Vary capture conditions across clips without choosing them from the label."""
    if frames < 1 or category not in CATEGORIES:
        raise ValueError("Invalid frame count or category")
    scene_seed, cue_seed, camera_seed = np.random.SeedSequence(seed).spawn(3)
    scene = np.random.default_rng(scene_seed)
    cue = np.random.default_rng(cue_seed)
    camera = np.random.default_rng(camera_seed)
    # Identity and scene are independent. A clip has one shared lighting/camera setup.
    subject = replace(subject, bg_rgb=tuple(scene.uniform(.16, .85, 3)))
    x0, y0 = scene.uniform(-.07, .07, 2)
    light = scene.uniform([-.95, -.55], [.95, .45])
    ambient, shading = scene.uniform([.30, .35], [.56, .67])
    white_balance = scene.uniform(.90, 1.10, 3)
    catchlight = scene.random() < .65
    motion = scene.uniform(.003, .017)
    focus = scene.uniform(0, .75)
    grain = scene.uniform(.005, .026)
    texture = scene.uniform(.002, .016)
    strength = scene.uniform(.60, 1.0)
    # Some scenes have patterned walls, others are smooth.
    freq = scene.uniform(2, 15, 2)
    backdrop = scene.choice([0, .025, .055]) * np.sin(freq[0]*X + freq[1]*Y)
    clip = np.empty((frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for t in range(frames):
        dx, dy = (x0, y0) + scene.normal(0, motion, 2)
        lx, ly = light + scene.normal(0, .025, 2)
        base, face, eyes, depth = _render_base_face(
            subject, X, Y, dx, dy, lx, ly, ambient, shading, white_balance, catchlight, scene)
        background = ((X-dx)/.44)**2 + ((Y-dy+.06)/.54)**2 > 1
        base += (backdrop * background)[..., None]
        base += (scene.normal(0, texture, X.shape)*face)[..., None]
        marked = _apply_presentation_cues(base, face, eyes, depth, X, Y, category,
                                          subject, dx, dy, lx, ly, cue)
        # Keep the legacy drawing effects off the background and frame boundaries.
        image = np.where(face[..., None], base + strength*(marked-base), base)
        # Local sums avoid propagating rounding changes from the face to far edges.
        pad = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
        horizontal = (pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]) / 3
        blurred = (horizontal[:-2] + horizontal[1:-1] + horizontal[2:]) / 3
        image += focus * (blurred - image)
        image += camera.normal(0, grain, image.shape)
        clip[t] = np.clip(np.rint(image*255), 0, 255).astype(np.uint8)
    return clip


def load_clip(path):
    clip = np.load(path, mmap_mode="r", allow_pickle=False)
    if clip.dtype != np.uint8 or clip.ndim != 4 or clip.shape[1:] != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError("Expected an array of 112 by 112 RGB frames")
    return clip


def generate(root, frames=5):
    root = Path(root)
    if frames < 1:
        raise ValueError("Choose at least one frame")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a fresh directory for the second simulation.")
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, (split, category, index, subject) in enumerate(plan()):
        path = Path(split, category, f"{subject.subject_id}-{index:03d}.npy")
        dest = root / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        clip = render_clip(subject, category, frames, [DATA_SEED, 99, number])
        np.save(dest, clip, allow_pickle=False)
        rows.append([path.as_posix(), split, subject.subject_id, category,
                     int(category == "bona_fide"), hashlib.sha256(dest.read_bytes()).hexdigest()])
    with (root / "protocol.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["path", "split", "subject_id", "category", "label", "sha256"])
        writer.writerows(rows)
    info = dict(dataset_name=VERSION, seed=DATA_SEED, frames_per_video=frames,
                clips=len(rows), counts=COUNTS, numpy_version=np.__version__)
    (root / "dataset_metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    print(generate("data/simulation_v2"))
