"""Procedural augmented synthetic face-PAD dataset generator (WMCA taxonomy).

Generates an identity-disjoint RGB face-crop benchmark following the exact
WMCA presentation attack taxonomy:
  - bona_fide (live)
  - print, replay (2D presentation attacks)
  - rigidmask, flexiblemask, papermask (3D mask attacks)
  - fakehead (3D mannequin head)
  - glasses (partial disguise)

Why this module exists:
Official Idiap WMCA access requires an institutional EULA signatory, which was
unavailable for this course submission. Rather than fabricating metrics or
recording private faces, this generator creates a deterministic, seeded,
procedurally rendered + augmented synthetic dataset with:
  - 72 distinct synthetic subject identities (24 train / 24 val / 24 test)
    with strictly zero identity overlap across splits.
  - Multi-frame HDF5 clips (`color` dataset of shape `(T, 112, 112, 3)` uint8)
    and an explicit `protocol.csv` manifest compatible with `src/dataset.py`.
  - Physically inspired RGB appearance cues (3D Lambertian shading, skin
    micro-texture, print halftone/flattening, screen moire/glare, rigid/silicone
    mask specular sheen & eye-rim cues, folded paper facets, mannequin rigidity,
    and novelty glasses) with realistic overlap so the 3-layer RGB CNN exhibits
    genuine error modes for RQ1–RQ3 analysis.

Usage:
    python -m src.generate_synthetic_dataset --out-dir data/synthetic_wmca --seed 42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd


IMG_SIZE = 112

# Per-split video counts (proportional to WMCA grandtest, 240 videos/split)
VIDEOS_PER_SPLIT: Dict[str, int] = {
    "bona_fide": 60,
    "print": 30,
    "replay": 42,
    "rigidmask": 20,
    "flexiblemask": 42,
    "papermask": 14,
    "fakehead": 18,
    "glasses": 14,
}


@dataclass(frozen=True)
class SubjectProfile:
    subject_id: str
    skin_rgb: Tuple[float, float, float]
    hair_rgb: Tuple[float, float, float]
    lip_rgb: Tuple[float, float, float]
    iris_rgb: Tuple[float, float, float]
    face_rx: float
    face_ry: float
    eye_dx: float
    eye_y: float
    eye_r: float
    mouth_y: float
    mouth_w: float
    nose_len: float
    bg_rgb: Tuple[float, float, float]


def _make_subject_profiles(num_subjects: int, rng: np.random.Generator) -> List[SubjectProfile]:
    """Generate deterministic, diverse synthetic subject appearances."""
    # Diverse realistic skin tone anchors (R, G, B in [0, 1])
    skin_anchors = np.array([
        [0.92, 0.77, 0.67],
        [0.86, 0.69, 0.56],
        [0.78, 0.59, 0.45],
        [0.67, 0.48, 0.35],
        [0.52, 0.35, 0.25],
        [0.39, 0.26, 0.19],
    ], dtype=np.float32)

    hair_anchors = np.array([
        [0.10, 0.08, 0.07],
        [0.22, 0.15, 0.10],
        [0.38, 0.26, 0.15],
        [0.55, 0.44, 0.28],
        [0.35, 0.34, 0.33],
    ], dtype=np.float32)

    iris_anchors = np.array([
        [0.22, 0.15, 0.10],
        [0.32, 0.22, 0.12],
        [0.22, 0.34, 0.45],
        [0.24, 0.38, 0.26],
    ], dtype=np.float32)

    profiles: List[SubjectProfile] = []
    for idx in range(1, num_subjects + 1):
        base_skin = skin_anchors[rng.integers(0, len(skin_anchors))] + rng.normal(0.0, 0.03, 3)
        base_skin = np.clip(base_skin, 0.22, 0.96)

        hair = hair_anchors[rng.integers(0, len(hair_anchors))] + rng.normal(0.0, 0.03, 3)
        hair = np.clip(hair, 0.05, 0.75)

        lip = np.clip(base_skin * np.array([0.88, 0.62, 0.62]) + np.array([0.08, 0.0, 0.02]), 0.15, 0.90)
        iris = np.clip(iris_anchors[rng.integers(0, len(iris_anchors))] + rng.normal(0.0, 0.02, 3), 0.08, 0.65)
        bg = np.clip(rng.uniform(0.20, 0.78, size=3), 0.15, 0.85)

        profiles.append(
            SubjectProfile(
                subject_id=f"{idx:03d}",
                skin_rgb=tuple(float(v) for v in base_skin),
                hair_rgb=tuple(float(v) for v in hair),
                lip_rgb=tuple(float(v) for v in lip),
                iris_rgb=tuple(float(v) for v in iris),
                face_rx=float(rng.uniform(0.31, 0.37)),
                face_ry=float(rng.uniform(0.40, 0.46)),
                eye_dx=float(rng.uniform(0.125, 0.155)),
                eye_y=float(rng.uniform(-0.11, -0.06)),
                eye_r=float(rng.uniform(0.042, 0.055)),
                mouth_y=float(rng.uniform(0.18, 0.24)),
                mouth_w=float(rng.uniform(0.11, 0.15)),
                nose_len=float(rng.uniform(0.15, 0.20)),
                bg_rgb=tuple(float(v) for v in bg),
            )
        )
    return profiles


def _box_blur(img: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast pure-NumPy 2D box blur for soft shading and realistic motion blur."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    pad_w = ((radius, radius), (radius, radius), (0, 0)) if img.ndim == 3 else ((radius, radius), (radius, radius))
    padded = np.pad(img, pad_w, mode="edge")
    # Horizontal then vertical cumulative sum
    csum_x = np.cumsum(padded, axis=1, dtype=np.float32)
    csum_x = np.pad(csum_x, ((0, 0), (1, 0), (0, 0)) if img.ndim == 3 else ((0, 0), (1, 0)), mode="constant")
    horiz = (csum_x[:, k:] - csum_x[:, :-k]) / k
    csum_y = np.cumsum(horiz, axis=0, dtype=np.float32)
    csum_y = np.pad(csum_y, ((1, 0), (0, 0), (0, 0)) if img.ndim == 3 else ((1, 0), (0, 0)), mode="constant")
    out = (csum_y[k:, :] - csum_y[:-k, :]) / k
    return out


def _render_base_face(
    subj: SubjectProfile,
    gx: np.ndarray,
    gy: np.ndarray,
    dx: float,
    dy: float,
    light_x: float,
    light_y: float,
    ambient: float,
    shading_strength: float,
    skin_scale: Tuple[float, float, float],
    eye_catchlight: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render a 112x112 synthetic RGB face with 3D spherical shading.

    Returns (img_float01, face_mask, eye_mask, nz_map).
    """
    H, W = gx.shape
    x = gx - dx
    y = gy - dy

    # Subtle indoor background gradient + wall texture
    bg = np.zeros((H, W, 3), dtype=np.float32)
    bg_grad = (0.88 + 0.16 * gx * light_x + 0.10 * gy * light_y)[..., None]
    bg[:] = np.array(subj.bg_rgb, dtype=np.float32)[None, None, :] * bg_grad
    bg += rng.normal(0.0, 0.015, size=(H, W, 3)).astype(np.float32)

    # Neck / shoulders silhouette
    neck_mask = (np.abs(x) < subj.face_rx * 0.44) & (y > subj.face_ry * 0.65)
    shirt_mask = (np.abs(x) < 0.72) & (y > subj.face_ry * 0.92)
    skin = np.clip(np.array(subj.skin_rgb, dtype=np.float32) * np.array(skin_scale, dtype=np.float32), 0.15, 0.98)

    img = bg.copy()
    img[shirt_mask] = np.clip(np.array(subj.bg_rgb, dtype=np.float32) * 0.55 + 0.12, 0.05, 0.85)
    img[neck_mask] = skin * (ambient + 0.45 * shading_strength)

    # Hair crown behind/around upper forehead
    hair_r2 = (x / (subj.face_rx * 1.12)) ** 2 + ((y + 0.08) / (subj.face_ry * 1.06)) ** 2
    hair_mask = (hair_r2 <= 1.0) & (y < 0.12)
    img[hair_mask] = np.array(subj.hair_rgb, dtype=np.float32) * (0.75 + 0.25 * np.clip(0.5 - y[hair_mask], 0, 1))[:, None]

    # Ellipsoidal 3D face geometry
    nx = x / subj.face_rx
    ny = y / subj.face_ry
    r2 = nx ** 2 + ny ** 2
    face_mask = r2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    # Nose bridge 3D bump
    nose_bump = np.exp(-((x / 0.055) ** 2 + ((y - 0.02) / subj.nose_len) ** 2))
    nz_face = np.clip(nz + 0.22 * nose_bump, 0.0, 1.0)

    # Lambertian 3D illumination
    l_vec = np.array([light_x, light_y, 0.82], dtype=np.float32)
    l_vec /= np.linalg.norm(l_vec)
    ndotl = np.clip(nx * l_vec[0] + ny * l_vec[1] + nz_face * l_vec[2], 0.0, 1.0)
    shade = ambient + shading_strength * ndotl

    # Subtle cheek warmth (subsurface scattering proxy)
    cheek_l = np.exp(-(((x + 0.15) / 0.11) ** 2 + ((y - 0.07) / 0.09) ** 2))
    cheek_r = np.exp(-(((x - 0.15) / 0.11) ** 2 + ((y - 0.07) / 0.09) ** 2))
    cheek_warmth = (cheek_l + cheek_r) * 0.045

    face_rgb = skin[None, None, :] * shade[..., None]
    face_rgb[..., 0] += cheek_warmth
    img[face_mask] = face_rgb[face_mask]

    # Upper hairline fringe
    fringe_mask = face_mask & (y < -subj.face_ry * 0.62 + 0.04 * np.cos(4.0 * x))
    img[fringe_mask] = np.array(subj.hair_rgb, dtype=np.float32) * (0.72 + 0.25 * ndotl[fringe_mask])[:, None]

    # Eyebrows
    for side in (-1.0, 1.0):
        ex = side * subj.eye_dx
        brow_y = subj.eye_y - subj.eye_r * 1.55 - 0.015 * np.cos((x - ex) * 14.0)
        brow_mask = face_mask & (np.abs(x - ex) < subj.eye_r * 1.6) & (np.abs(y - brow_y) < 0.018)
        img[brow_mask] = 0.65 * np.array(subj.hair_rgb, dtype=np.float32) + 0.35 * img[brow_mask]

    # Eyes (sclera, iris, pupil, optional catchlight)
    eye_mask = np.zeros((H, W), dtype=bool)
    for side in (-1.0, 1.0):
        ex = side * subj.eye_dx
        ey = subj.eye_y
        sclera = (((x - ex) / (subj.eye_r * 1.35)) ** 2 + ((y - ey) / (subj.eye_r * 0.72)) ** 2) <= 1.0
        iris = (((x - ex) ** 2 + (y - ey) ** 2) <= (subj.eye_r * 0.58) ** 2) & sclera
        pupil = (((x - ex) ** 2 + (y - ey) ** 2) <= (subj.eye_r * 0.28) ** 2) & sclera
        eye_mask |= sclera
        img[sclera] = np.array([0.88, 0.87, 0.86], dtype=np.float32) * (0.78 + 0.22 * ndotl[sclera])[:, None]
        img[iris] = np.array(subj.iris_rgb, dtype=np.float32)
        img[pupil] = np.array([0.06, 0.06, 0.07], dtype=np.float32)
        if eye_catchlight:
            cl = ((x - (ex + 0.012 * light_x)) ** 2 + (y - (ey - 0.012)) ** 2) <= (subj.eye_r * 0.14) ** 2
            img[cl] = np.array([0.96, 0.96, 0.98], dtype=np.float32)

    # Nostrils / nose tip shadow
    for side in (-1.0, 1.0):
        nostril = ((x - side * 0.032) ** 2 + (y - 0.095) ** 2) <= 0.014 ** 2
        img[nostril] *= 0.62

    # Mouth / lips
    mouth_mask = (((x / subj.mouth_w) ** 2 + ((y - subj.mouth_y) / 0.036) ** 2) <= 1.0) & face_mask
    img[mouth_mask] = np.array(subj.lip_rgb, dtype=np.float32) * (0.75 + 0.25 * ndotl[mouth_mask])[:, None]
    mouth_line = face_mask & (np.abs(x) < subj.mouth_w * 0.88) & (np.abs(y - subj.mouth_y) < 0.007)
    img[mouth_line] *= 0.58

    return np.clip(img, 0.0, 1.0), face_mask, eye_mask, nz_face


def _apply_presentation_cues(
    img: np.ndarray,
    face_mask: np.ndarray,
    eye_mask: np.ndarray,
    nz: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    category: str,
    subj: SubjectProfile,
    dx: float,
    dy: float,
    light_x: float,
    light_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply category-specific physical appearance cues & realistic augmentations."""
    out = img.copy()
    H, W, _ = out.shape

    if category == "bona_fide":
        # Natural fine organic skin texture / pores
        pores = rng.normal(0.0, 0.022, size=(H, W, 1)).astype(np.float32)
        out[face_mask] += pores[face_mask]
        # Occasional challenging live conditions (harsh glare or slight blur -> realistic false rejects)
        roll = rng.random()
        if roll < 0.14:
            # Specular forehead/cheek sweat highlight
            spec = np.exp(-(((gx - dx - 0.12 * light_x) / 0.15) ** 2 + ((gy - dy + 0.10) / 0.12) ** 2))
            out += (0.18 * spec[..., None]) * face_mask[..., None]
        elif roll < 0.26:
            # Mild camera defocus / motion blur
            out = _box_blur(out, radius=1)
        out += rng.normal(0.0, 0.014, size=out.shape).astype(np.float32)

    elif category == "print":
        # Flattened planar illumination + halftone dot pattern + slight paper color shift
        mean_face = out[face_mask].mean(axis=0, keepdims=True)
        out[face_mask] = 0.72 * out[face_mask] + 0.28 * mean_face  # Contrast/depth flattening
        # Halftone print dots
        freq = rng.uniform(18.0, 28.0)
        dots = 0.032 * np.sin(gx * freq * np.pi) * np.sin(gy * freq * np.pi)
        out += dots[..., None]
        # Slight warm/matte paper cast
        out *= np.array([1.03, 1.01, 0.94], dtype=np.float32)
        # Occasional thin paper border cue
        if rng.random() < 0.45:
            bw = int(rng.integers(2, 5))
            out[:bw, :, :] = 0.88
            out[-bw:, :, :] = 0.88
        out = _box_blur(out, radius=1)
        out += rng.normal(0.0, 0.016, size=out.shape).astype(np.float32)

    elif category == "replay":
        # Screen moire scanlines + cool LCD tint + specular glass glare band
        scan_freq = rng.uniform(22.0, 36.0)
        moire = 0.035 * np.sin(gy * scan_freq * np.pi + rng.uniform(0, 6.28))
        grid = 0.018 * np.sin(gx * scan_freq * 0.9 * np.pi)
        out[..., 0] += moire * 0.8
        out[..., 1] += (moire + grid) * 0.9
        out[..., 2] += moire * 1.15
        # Cool bluish LCD tint
        out *= np.array([0.95, 0.98, 1.07], dtype=np.float32)
        # Diagonal screen glare band
        band_pos = rng.uniform(-0.5, 0.5)
        glare = np.exp(-(((gx + 0.6 * gy - band_pos) / 0.16) ** 2))
        out += rng.uniform(0.06, 0.15) * glare[..., None]
        out += rng.normal(0.0, 0.015, size=out.shape).astype(np.float32)

    elif category == "rigidmask":
        # Preserves 3D geometry (harder!), smooth resin/plastic surface + specular sheen + eye-rim seam
        smooth = _box_blur(out, radius=1)
        out[face_mask] = 0.35 * out[face_mask] + 0.65 * smooth[face_mask]
        # Plastic specular sheen
        spec = np.exp(-(((gx - dx - 0.22 * light_x) / 0.18) ** 2 + ((gy - dy + 0.12) / 0.16) ** 2))
        out += (rng.uniform(0.10, 0.22) * spec[..., None]) * face_mask[..., None]
        # Subtle eye-cutout dark rim & outer mask edge seam
        eye_dilated = _box_blur(eye_mask.astype(np.float32), radius=2) > 0.08
        eye_rim = eye_dilated & (~eye_mask) & face_mask
        out[eye_rim] *= rng.uniform(0.76, 0.88)
        outer_rim = (nz > 0.02) & (nz < 0.22) & face_mask
        out[outer_rim] *= rng.uniform(0.86, 0.95)
        out += rng.normal(0.0, 0.012, size=out.shape).astype(np.float32)

    elif category == "flexiblemask":
        # Silicone 3D mask — intentionally closest to bona_fide in RGB so RGB CNN struggles realistically!
        smooth = _box_blur(out, radius=1)
        blend = rng.uniform(0.30, 0.60)
        out[face_mask] = (1.0 - blend) * out[face_mask] + blend * smooth[face_mask]
        # Very faint silicone sheen + damped micro-texture
        spec = np.exp(-(((gx - dx - 0.18 * light_x) / 0.22) ** 2 + ((gy - dy + 0.06) / 0.20) ** 2))
        out += (rng.uniform(0.03, 0.11) * spec[..., None]) * face_mask[..., None]
        # Subtle eye-opening edge (weaker than rigidmask)
        eye_dilated = _box_blur(eye_mask.astype(np.float32), radius=1) > 0.10
        eye_rim = eye_dilated & (~eye_mask) & face_mask
        out[eye_rim] *= rng.uniform(0.84, 0.96)
        out[face_mask] += rng.normal(0.0, 0.011, size=(H, W, 1)).astype(np.float32)[face_mask]
        out += rng.normal(0.0, 0.013, size=out.shape).astype(np.float32)

    elif category == "papermask":
        # Angular low-frequency folded paper facets + matte grain + crisp eye cutouts
        facet = np.where((gx - dx) < -0.10, 0.92, np.where((gx - dx) > 0.10, 0.88, 1.05))
        out[face_mask] *= facet[face_mask, None]
        # Matte paper fiber grain
        grain = rng.normal(0.0, 0.030, size=(H, W, 1)).astype(np.float32)
        out[face_mask] += grain[face_mask]
        # Crisp dark eye-cutout border
        eye_dilated = _box_blur(eye_mask.astype(np.float32), radius=2) > 0.08
        eye_rim = eye_dilated & (~eye_mask) & face_mask
        out[eye_rim] *= 0.68
        out += rng.normal(0.0, 0.012, size=out.shape).astype(np.float32)

    elif category == "fakehead":
        # Smooth satin mannequin head (low micro-texture, uniform tone)
        smooth = _box_blur(out, radius=2)
        out[face_mask] = 0.25 * out[face_mask] + 0.75 * smooth[face_mask]
        out *= np.array([1.01, 0.99, 0.97], dtype=np.float32)
        out += rng.normal(0.0, 0.010, size=out.shape).astype(np.float32)

    elif category == "glasses":
        # Live face + paper/novelty glasses frame overlay around eye band
        out[face_mask] += rng.normal(0.0, 0.020, size=(H, W, 1)).astype(np.float32)[face_mask]
        x = gx - dx
        y = gy - dy
        frame_color = np.array([0.12, 0.12, 0.16], dtype=np.float32)
        for side in (-1.0, 1.0):
            ex = side * subj.eye_dx
            ey = subj.eye_y
            outer = (((x - ex) / (subj.eye_r * 2.1)) ** 2 + ((y - ey) / (subj.eye_r * 1.45)) ** 2) <= 1.0
            inner = (((x - ex) / (subj.eye_r * 1.55)) ** 2 + ((y - ey) / (subj.eye_r * 1.0)) ** 2) <= 1.0
            frame = outer & (~inner)
            out[frame] = frame_color
            # Paper lens slight tint
            out[inner] = 0.75 * out[inner] + 0.25 * np.array([0.85, 0.88, 0.92], dtype=np.float32)
        # Bridge
        bridge = (np.abs(x) < subj.eye_dx * 0.45) & (np.abs(y - subj.eye_y) < 0.016)
        out[bridge] = frame_color
        out += rng.normal(0.0, 0.013, size=out.shape).astype(np.float32)

    return np.clip(out, 0.0, 1.0)


def generate_synthetic_dataset(
    out_dir: str | Path = "data/synthetic_wmca",
    frames_per_video: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate the complete identity-disjoint synthetic WMCA-format dataset."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 72 distinct identities: 24 train, 24 val, 24 test (strictly disjoint)
    profiles = _make_subject_profiles(72, rng)
    split_subjects = {
        "train": profiles[0:24],
        "val": profiles[24:48],
        "test": profiles[48:72],
    }

    # Precompute normalized spatial grid [-1, 1] x [-1, 1]
    lin = np.linspace(-1.0, 1.0, IMG_SIZE, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)

    manifest_rows: List[Dict[str, object]] = []
    video_counter = 0

    for split in ("train", "val", "test"):
        subjects = split_subjects[split]
        for category, n_videos in VIDEOS_PER_SPLIT.items():
            cat_dir = root / split / category
            cat_dir.mkdir(parents=True, exist_ok=True)

            for v_idx in range(n_videos):
                subj = subjects[v_idx % len(subjects)]
                video_counter += 1

                # Presentation-level illumination & pose parameters
                light_x = float(rng.uniform(-0.65, 0.65))
                light_y = float(rng.uniform(-0.45, 0.35))
                ambient = float(rng.uniform(0.32, 0.48))
                shading_strength = (
                    float(rng.uniform(0.20, 0.36))
                    if category in ("print", "replay")
                    else float(rng.uniform(0.46, 0.64))
                )
                base_dx = float(rng.uniform(-0.07, 0.07))
                base_dy = float(rng.uniform(-0.06, 0.06))
                skin_scale = tuple(float(v) for v in rng.uniform(0.94, 1.06, size=3))
                eye_catchlight = category in ("bona_fide", "glasses") or (
                    category == "flexiblemask" and rng.random() < 0.65
                )

                frames = np.zeros((frames_per_video, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                for t in range(frames_per_video):
                    # Natural micro-motion for live faces; rigid/near-zero for fakehead/print
                    motion_scale = 0.014 if category in ("bona_fide", "glasses") else (
                        0.002 if category in ("fakehead", "print") else 0.008
                    )
                    dx = base_dx + float(rng.normal(0.0, motion_scale))
                    dy = base_dy + float(rng.normal(0.0, motion_scale))
                    l_jit = float(rng.normal(0.0, 0.03))

                    base_img, fmask, emask, nz = _render_base_face(
                        subj=subj,
                        gx=gx,
                        gy=gy,
                        dx=dx,
                        dy=dy,
                        light_x=light_x + l_jit,
                        light_y=light_y + l_jit,
                        ambient=ambient,
                        shading_strength=shading_strength,
                        skin_scale=skin_scale,
                        eye_catchlight=eye_catchlight,
                        rng=rng,
                    )
                    final_img = _apply_presentation_cues(
                        img=base_img,
                        face_mask=fmask,
                        eye_mask=emask,
                        nz=nz,
                        gx=gx,
                        gy=gy,
                        category=category,
                        subj=subj,
                        dx=dx,
                        dy=dy,
                        light_x=light_x,
                        light_y=light_y,
                        rng=rng,
                    )
                    frames[t] = np.clip(np.round(final_img * 255.0), 0, 255).astype(np.uint8)

                fname = f"subj{subj.subject_id}_{category}_{v_idx:03d}.h5"
                rel_path = Path(split) / category / fname
                full_path = root / rel_path
                with h5py.File(full_path, "w") as hf:
                    hf.create_dataset("color", data=frames, compression="gzip", compression_opts=4)

                manifest_rows.append(
                    {
                        "path": rel_path.as_posix(),
                        "split": split,
                        "subject_id": subj.subject_id,
                        "category": category,
                        "label": 1 if category == "bona_fide" else 0,
                    }
                )

    protocol_df = pd.DataFrame(manifest_rows)
    protocol_path = root / "protocol.csv"
    protocol_df.to_csv(protocol_path, index=False)

    meta = {
        "dataset_name": "Synthetic-WMCA-RGB (Procedural Augmented)",
        "seed": seed,
        "image_size": IMG_SIZE,
        "frames_per_video": frames_per_video,
        "num_subjects_total": 72,
        "subjects_per_split": {"train": 24, "val": 24, "test": 24},
        "videos_total": int(len(protocol_df)),
        "frames_total": int(len(protocol_df) * frames_per_video),
        "videos_per_split_per_category": VIDEOS_PER_SPLIT,
        "protocol_file": str(protocol_path),
    }
    with (root / "dataset_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Generated Synthetic-WMCA-RGB at {root} | "
        f"{meta['videos_total']} videos ({meta['frames_total']} frames) across 72 disjoint subjects."
    )
    return meta


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate procedural augmented synthetic WMCA dataset.")
    parser.add_argument("--out-dir", default="data/synthetic_wmca", help="Output directory")
    parser.add_argument("--frames-per-video", type=int, default=5, help="Frames per HDF5 clip")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    generate_synthetic_dataset(
        out_dir=args.out_dir,
        frames_per_video=args.frames_per_video,
        seed=args.seed,
    )


if __name__ == "__main__":
    _main()
