"""Robust WMCA dataset inspector, protocol loader, and streaming PyTorch Dataset.

Supports the official Idiap WMCA RGB-only preprocessed release as well as
standard video/image exports without assuming a single rigid folder layout:

1. Inspects the actual directory tree on disk and summarizes file types.
2. Parses official protocol manifests (CSV/TSV/JSON/TXT) OR auto-discovers
   `train`/`dev`/`eval` folders containing `.hdf5`/`.h5`, `.mp4`/`.avi`/`.mov`,
   or `.jpg`/`.png` files.
3. Parses standard WMCA filenames:
       <client_id>_<session_id>_<presenter_id>_<type_id>_<pai_id>.<ext>
   and maps `type_id`/`pai_id` using an explicit user-supplied `pai_map.json`
   (or category labels from the official protocol/folder names). Unknown codes
   raise a clear, actionable error rather than guessing or silently skipping.
4. Enforces strict subject identity disjointness across train, val, and test.
5. Loads frames lazily from disk (no full-dataset RAM loading).
6. Crops faces using supplied bounding boxes, or optional pretrained MTCNN/Haar
   detector (never trained on liveness labels), or skips cropping when using
   Idiap's already face-cropped RGB preprocessed release.
7. Applies geometric + photometric augmentations to TRAINING data ONLY.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.simulation_v2 import load_clip
from src.config import ProjectConfig, normalize_category, normalize_split

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
HDF5_EXTS = {".hdf5", ".h5"}
SUPPORTED_EXTS = IMAGE_EXTS | VIDEO_EXTS | HDF5_EXTS

# Official WMCA filename pattern: <client_id>_<session_id>_<presenter_id>_<type_id>_<pai_id>
WMCA_STEM_RE = re.compile(
    r"^(?P<client_id>\d+)_(?P<session_id>\d+)_(?P<presenter_id>\d+)_"
    r"(?P<type_id>\d+)_(?P<pai_id>\d+)$"
)


# ---------------------------------------------------------------------------
# 1. Directory inspection
# ---------------------------------------------------------------------------

def inspect_directory(data_root: str | Path, max_sample_paths: int = 15) -> Dict[str, object]:
    """Inspect a WMCA directory tree and report structure without assuming layout."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(
            f"WMCA data root does not exist: {root}\n"
            "WMCA requires Idiap EULA approval. Please download the official "
            "RGB-only preprocessed archive from:\n"
            "  https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca\n"
            "upload/extract it to Google Drive, and update config.data_root."
        )

    ext_counts: Counter[str] = Counter()
    top_level = sorted(p.name for p in root.iterdir())
    sample_files: List[str] = []
    metadata_files: List[str] = []
    total_files = 0

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        total_files += 1
        ext = path.suffix.lower()
        ext_counts[ext or "<no_ext>"] += 1
        rel = str(path.relative_to(root))
        if ext in {".csv", ".tsv", ".json", ".txt", ".yaml", ".yml", ".md"}:
            metadata_files.append(rel)
        if ext in SUPPORTED_EXTS and len(sample_files) < max_sample_paths:
            sample_files.append(rel)

    return {
        "data_root": str(root),
        "top_level_entries": top_level,
        "total_files": total_files,
        "extension_counts": dict(ext_counts.most_common()),
        "metadata_files": sorted(metadata_files)[:50],
        "sample_media_files": sample_files,
    }


def print_directory_inspection(info: Dict[str, object]) -> None:
    """Print a concise human-readable directory inspection report."""
    print(f"Data root       : {info['data_root']}")
    print(f"Total files     : {info['total_files']:,}")
    print(f"Top-level items : {info['top_level_entries']}")
    print(f"File extensions : {info['extension_counts']}")
    if info["metadata_files"]:
        print(f"Metadata/protocol files found ({len(info['metadata_files'])}):")
        for m in info["metadata_files"][:20]:
            print(f"  - {m}")
    else:
        print("Metadata/protocol files found: NONE")
    print("Sample media files:")
    for s in info["sample_media_files"][:10]:
        print(f"  - {s}")


# ---------------------------------------------------------------------------
# 2. HDF5 / Video / Image low-level inspection & lazy frame loading
# ---------------------------------------------------------------------------

def _find_hdf5_frame_source(h5_obj: h5py.File) -> Tuple[str, str]:
    """Identify how RGB frames are stored inside an HDF5 file.

    Returns (mode, key):
      - ('dataset', key): single ndarray dataset of shape (T, C, H, W), (T, H, W, C),
                          (C, H, W), or (H, W, C)
      - ('group_frames', key): group containing per-frame datasets (e.g., Bob FrameContainer)
    """
    preferred_keys = ("color", "rgb", "RGB", "Color", "frames", "data", "images", "video")
    keys = list(h5_obj.keys())

    # Exact preferred key match
    for k in preferred_keys:
        if k in h5_obj:
            node = h5_obj[k]
            if isinstance(node, h5py.Dataset) and node.ndim in (3, 4):
                return ("dataset", k)
            if isinstance(node, h5py.Group) and len(node.keys()) > 0:
                return ("group_frames", k)

    # Bob FrameContainer often stores FrameContainer/array or FrameContainer/<idx>/data
    for k in keys:
        node = h5_obj[k]
        if isinstance(node, h5py.Group):
            sub_keys = list(node.keys())
            if "array" in sub_keys and isinstance(node["array"], h5py.Dataset):
                return ("dataset", f"{k}/array")
            for pk in preferred_keys:
                if pk in node and isinstance(node[pk], h5py.Dataset):
                    return ("dataset", f"{k}/{pk}")
            # Nested groups that contain 'data'
            numeric_children = [sk for sk in sub_keys if sk.isdigit()]
            if numeric_children:
                return ("group_frames", k)

    # Fallback: any 3D/4D dataset with 3 color channels
    for k in keys:
        node = h5_obj[k]
        if isinstance(node, h5py.Dataset) and node.ndim in (3, 4):
            shape = node.shape
            if 3 in shape or shape[-1] == 3 or (node.ndim == 4 and shape[1] == 3):
                return ("dataset", k)

    # Fallback: group with numeric frame keys directly at root
    if keys and all(k.isdigit() for k in keys):
        return ("group_frames", "")

    raise KeyError(
        f"Could not locate RGB frame dataset inside HDF5 file. Top-level keys: {keys}"
    )


def inspect_hdf5_file(path: str | Path) -> Dict[str, object]:
    """Return schema summary of an HDF5 file for verification."""
    def _walk(name: str, obj: object, out: List[str]) -> None:
        if isinstance(obj, h5py.Dataset):
            out.append(f"{name}: shape={obj.shape}, dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            out.append(f"{name}/ (Group, {len(obj.keys())} items)")

    items: List[str] = []
    with h5py.File(path, "r") as hf:
        hf.visititems(lambda name, obj: _walk(name, obj, items))
        mode, key = _find_hdf5_frame_source(hf)
    return {"path": str(path), "detected_source": (mode, key), "structure": items[:40]}


def _sorted_group_frame_keys(group: h5py.Group) -> List[str]:
    keys = list(group.keys())
    try:
        return sorted(keys, key=lambda x: int(x))
    except ValueError:
        return sorted(keys)


def get_media_frame_count(path: str | Path) -> int:
    """Return the number of RGB frames available in an image, video, or HDF5 file."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        return len(load_clip(p))
    if ext in IMAGE_EXTS:
        return 1
    if ext in HDF5_EXTS:
        with h5py.File(p, "r") as hf:
            mode, key = _find_hdf5_frame_source(hf)
            if mode == "dataset":
                ds = hf[key]
                return 1 if ds.ndim == 3 else int(ds.shape[0])
            grp = hf if key == "" else hf[key]
            return len(grp.keys())
    if ext in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise IOError(f"Failed to open video file: {p}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n <= 0:
            raise ValueError(f"Video reports {n} frames: {p}")
        return n
    raise ValueError(f"Unsupported media file extension: {p}")


def _to_hwc_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert an arbitrary RGB frame array to HxWx3 uint8."""
    a = np.asarray(arr)
    if a.ndim != 3:
        raise ValueError(f"Expected 3D frame array, got shape {a.shape}.")
    # Convert CHW -> HWC when first dim is channel dim
    if a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.transpose(a, (1, 2, 0))
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    elif a.shape[-1] == 4:
        a = a[..., :3]
    if a.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel RGB frame, got shape {a.shape}.")

    if np.issubdtype(a.dtype, np.floating):
        a_max = float(np.nanmax(a)) if a.size else 0.0
        if a_max <= 1.0 + 1e-6:
            a = np.clip(a * 255.0, 0.0, 255.0)
        else:
            a = np.clip(a, 0.0, 255.0)
        return a.astype(np.uint8)
    return np.clip(a, 0, 255).astype(np.uint8)


def load_rgb_frame(path: str | Path, frame_idx: int = 0) -> np.ndarray:
    """Load a single RGB frame (HxWx3 uint8) lazily from image, video, or HDF5."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".rgb":
        from src.celeba_spoof import read_crop
        return read_crop(p, int(frame_idx))
    if ext == ".npy":
        return load_clip(p)[frame_idx].copy()
    if ext in IMAGE_EXTS:
        with Image.open(p) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    if ext in HDF5_EXTS:
        with h5py.File(p, "r") as hf:
            mode, key = _find_hdf5_frame_source(hf)
            if mode == "dataset":
                ds = hf[key]
                arr = ds[()] if ds.ndim == 3 else ds[int(frame_idx)]
                return _to_hwc_uint8_rgb(arr)
            grp = hf if key == "" else hf[key]
            fkeys = _sorted_group_frame_keys(grp)
            fkey = fkeys[int(frame_idx)]
            node = grp[fkey]
            if isinstance(node, h5py.Dataset):
                return _to_hwc_uint8_rgb(node[()])
            if isinstance(node, h5py.Group):
                for subk in ("color", "rgb", "data", "array", "image"):
                    if subk in node and isinstance(node[subk], h5py.Dataset):
                        return _to_hwc_uint8_rgb(node[subk][()])
                raise KeyError(
                    f"Frame group '{fkey}' in {p} has no recognized dataset. Keys: {list(node.keys())}"
                )

    if ext in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise IOError(f"Failed to open video file: {p}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame_bgr = cap.read()
        cap.release()
        if not ok or frame_bgr is None:
            raise IOError(f"Failed to read frame {frame_idx} from video: {p}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    raise ValueError(f"Unsupported media file extension: {p}")


def try_read_hdf5_bbox(path: str | Path, frame_idx: int = 0) -> Optional[Tuple[int, int, int, int]]:
    """Attempt to read a dataset-supplied bounding box (x1, y1, x2, y2) from HDF5."""
    p = Path(path)
    if p.suffix.lower() not in HDF5_EXTS:
        return None
    bbox_keys = ("annotations", "bbox", "bboxes", "bounding_box", "face_bbox")
    try:
        with h5py.File(p, "r") as hf:
            for k in bbox_keys:
                if k in hf and isinstance(hf[k], h5py.Dataset):
                    arr = hf[k]
                    box = arr[()] if arr.ndim == 1 else arr[int(frame_idx)]
                    vals = [int(round(float(v))) for v in np.asarray(box).reshape(-1)[:4]]
                    if len(vals) == 4:
                        return (vals[0], vals[1], vals[2], vals[3])
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# 3. Protocol loading, WMCA filename parsing, and identity-disjoint validation
# ---------------------------------------------------------------------------

def parse_wmca_filename(path: str | Path) -> Optional[Dict[str, str]]:
    """Parse standard WMCA filename '<client>_<session>_<presenter>_<type>_<pai>'."""
    stem = Path(path).stem
    m = WMCA_STEM_RE.match(stem)
    if not m:
        return None
    return m.groupdict()


def load_pai_map(pai_map_file: Optional[str | Path]) -> Dict[str, str]:
    """Load an explicit JSON mapping from 'type_id_pai_id' or 'type_id' -> category."""
    if not pai_map_file:
        return {}
    p = Path(pai_map_file)
    if not p.exists():
        raise FileNotFoundError(f"pai_map_file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k).strip(): normalize_category(v) for k, v in raw.items()}


def load_bbox_annotations(bbox_file: Optional[str | Path]) -> Dict[Tuple[str, int], Tuple[int, int, int, int]]:
    """Load optional bounding box annotations from CSV or JSON.

    CSV columns supported: path (or file/video_id), optional frame_idx, x1, y1, x2, y2
    (or x, y, w, h).
    """
    if not bbox_file:
        return {}
    p = Path(bbox_file)
    if not p.exists():
        raise FileNotFoundError(f"bbox_file not found: {p}")

    out: Dict[Tuple[str, int], Tuple[int, int, int, int]] = {}
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for key, vals in data.items():
            if isinstance(vals, dict):
                x1, y1, x2, y2 = int(vals["x1"]), int(vals["y1"]), int(vals["x2"]), int(vals["y2"])
            else:
                x1, y1, x2, y2 = (int(v) for v in vals[:4])
            out[(str(key), 0)] = (x1, y1, x2, y2)
        return out

    df = pd.read_csv(p)
    cols = {c.lower(): c for c in df.columns}
    path_col = next((cols[k] for k in ("path", "file", "filename", "video_id") if k in cols), None)
    if path_col is None:
        raise ValueError(f"bbox_file {p} needs a path/file/filename/video_id column.")
    frame_col = next((cols[k] for k in ("frame_idx", "frame", "frame_id") if k in cols), None)

    for _, row in df.iterrows():
        key = str(row[path_col])
        fidx = int(row[frame_col]) if frame_col is not None else 0
        if all(k in cols for k in ("x1", "y1", "x2", "y2")):
            box = (
                int(round(float(row[cols["x1"]]))),
                int(round(float(row[cols["y1"]]))),
                int(round(float(row[cols["x2"]]))),
                int(round(float(row[cols["y2"]]))),
            )
        elif all(k in cols for k in ("x", "y", "w", "h")):
            x = float(row[cols["x"]])
            y = float(row[cols["y"]])
            w = float(row[cols["w"]])
            h = float(row[cols["h"]])
            box = (int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)))
        else:
            raise ValueError(
                f"bbox_file {p} must contain either (x1, y1, x2, y2) or (x, y, w, h)."
            )
        out[(key, fidx)] = box
    return out


def _resolve_category(
    raw_cat: Optional[str],
    parsed_name: Optional[Dict[str, str]],
    pai_map: Dict[str, str],
    file_path: Path,
    root: Path,
) -> str:
    """Resolve presentation category without silent guessing."""
    if raw_cat is not None and str(raw_cat).strip() != "":
        return normalize_category(str(raw_cat))

    if parsed_name is not None:
        key_full = f"{parsed_name['type_id']}_{parsed_name['pai_id']}"
        key_type = parsed_name["type_id"]
        if key_full in pai_map:
            return pai_map[key_full]
        if key_type in pai_map:
            return pai_map[key_type]

    # Try matching any parent directory name against known category aliases
    rel_parts = file_path.relative_to(root).parts[:-1]
    for part in reversed(rel_parts):
        try:
            return normalize_category(part)
        except ValueError:
            continue

    hint = ""
    if parsed_name is not None:
        hint = (
            f" Parsed WMCA code: type_id={parsed_name['type_id']!r}, "
            f"pai_id={parsed_name['pai_id']!r} (key='{parsed_name['type_id']}_{parsed_name['pai_id']}')."
        )
    raise ValueError(
        f"Cannot unambiguously determine category for file: {file_path}.{hint}\n"
        "Please supply a `pai_map.json` file mapping your licensed WMCA archive's "
        "official type_id/pai_id codes (from Idiap's README) to canonical categories "
        "(bona_fide, print, replay, rigidmask, flexiblemask, papermask, fakehead, glasses)."
    )


def _infer_split_from_path(file_path: Path, root: Path) -> Optional[str]:
    for part in file_path.relative_to(root).parts[:-1]:
        try:
            return normalize_split(part)
        except ValueError:
            continue
    return None


def _load_manifest_from_protocol_file(
    protocol_file: Path,
    data_root: Path,
    pai_map: Dict[str, str],
) -> pd.DataFrame:
    """Load video/image manifest from an explicit CSV, TSV, JSON, or TXT protocol file."""
    if not protocol_file.exists():
        raise FileNotFoundError(f"protocol_file not found: {protocol_file}")

    ext = protocol_file.suffix.lower()
    if ext == ".json":
        df = pd.read_json(protocol_file)
    elif ext == ".tsv":
        df = pd.read_csv(protocol_file, sep="\t")
    elif ext == ".txt":
        # Handle whitespace-separated Idiap/Bob protocol lists cleanly
        df = pd.read_csv(protocol_file, sep=r"\s+", comment="#")
    else:
        df = pd.read_csv(protocol_file, dtype=str, keep_default_na=False)

    cols = {c.lower(): c for c in df.columns}
    path_col = next(
        (cols[k] for k in ("path", "file", "filepath", "filename", "video_path", "stem") if k in cols),
        None,
    )
    split_col = next((cols[k] for k in ("split", "subset", "group", "fold") if k in cols), None)
    subject_col = next(
        (cols[k] for k in ("subject_id", "client_id", "identity", "subject", "client", "id") if k in cols),
        None,
    )
    cat_col = next(
        (cols[k] for k in ("category", "attack_type", "pai_category", "pai_name", "class_name") if k in cols),
        None,
    )
    label_col = next((cols[k] for k in ("label", "binary_label", "is_live") if k in cols), None)

    if path_col is None or split_col is None:
        raise ValueError(
            f"Protocol file {protocol_file} must include path/file and split/subset columns. "
            f"Found columns: {list(df.columns)}"
        )

    records: List[Dict[str, object]] = []
    for _, row in df.iterrows():
        raw_p = Path(str(row[path_col]).strip())
        full_p = raw_p if raw_p.is_absolute() else (data_root / raw_p)
        if not full_p.exists():
            # Allow protocol files that omit extension (common in Bob lists)
            found = None
            for cand_ext in SUPPORTED_EXTS:
                cand = full_p.with_suffix(cand_ext)
                if cand.exists():
                    found = cand
                    break
            if found is None:
                raise FileNotFoundError(
                    f"File listed in protocol manifest does not exist: {full_p}"
                )
            full_p = found

        split = normalize_split(str(row[split_col]))
        parsed = parse_wmca_filename(full_p)

        if subject_col is not None and pd.notna(row[subject_col]):
            subject_id = str(row[subject_col]).strip()
        elif parsed is not None:
            subject_id = parsed["client_id"]
        else:
            raise ValueError(
                f"Cannot determine subject_id for {full_p}. Include a 'subject_id' or "
                "'client_id' column in the protocol file."
            )

        session_id = parsed["session_id"] if parsed is not None else "unknown"
        raw_cat = str(row[cat_col]) if (cat_col is not None and pd.notna(row[cat_col])) else None
        category = _resolve_category(raw_cat, parsed, pai_map, full_p, data_root)
        binary_label = 1 if category == "bona_fide" else 0

        if label_col is not None and pd.notna(row[label_col]):
            provided_label = int(row[label_col])
            if provided_label != binary_label:
                raise ValueError(
                    f"Label mismatch for {full_p}: category={category!r} implies "
                    f"{binary_label}, but protocol label={provided_label}."
                )

        records.append(
            {
                "path": str(full_p),
                "video_id": str(full_p.relative_to(data_root)) if full_p.is_relative_to(data_root) else full_p.stem,
                "split": split,
                "subject_id": subject_id,
                "session_id": session_id,
                "category": category,
                "binary_label": binary_label,
                "type_id": parsed["type_id"] if parsed else "",
                "pai_id": parsed["pai_id"] if parsed else "",
            }
        )

    return pd.DataFrame(records)


def _discover_manifest_from_folders(
    data_root: Path,
    pai_map: Dict[str, str],
) -> pd.DataFrame:
    """Auto-discover WMCA manifest from split/category folders or WMCA filenames."""
    media_files = sorted(
        p for p in data_root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not media_files:
        raise FileNotFoundError(
            f"No supported media files ({sorted(SUPPORTED_EXTS)}) found under {data_root}."
        )

    records: List[Dict[str, object]] = []
    unresolved_codes: Counter[str] = Counter()
    missing_split = 0

    for full_p in media_files:
        split = _infer_split_from_path(full_p, data_root)
        if split is None:
            missing_split += 1
            continue
        parsed = parse_wmca_filename(full_p)
        try:
            category = _resolve_category(None, parsed, pai_map, full_p, data_root)
        except ValueError:
            if parsed is not None:
                unresolved_codes[f"{parsed['type_id']}_{parsed['pai_id']}"] += 1
            else:
                unresolved_codes["<unparsed_filename>"] += 1
            continue

        if parsed is not None:
            subject_id = parsed["client_id"]
            session_id = parsed["session_id"]
        else:
            # Try to extract subject id from folder/file naming pattern like subject_01 / client_001
            rel_str = str(full_p.relative_to(data_root))
            subj_match = re.search(r"(?:subj|subject|client|id)[_-]?(\d+)", rel_str, re.IGNORECASE)
            if subj_match:
                subject_id = subj_match.group(1)
            else:
                raise ValueError(
                    f"Cannot determine subject_id for {full_p} (required to verify "
                    "identity-disjoint splits). Please supply an official protocol CSV "
                    "with a 'subject_id' column."
                )
            session_id = "unknown"

        binary_label = 1 if category == "bona_fide" else 0
        # For individual image folders grouped by video directory, keep video_id at parent level
        if full_p.suffix.lower() in IMAGE_EXTS:
            parent_rel = full_p.parent.relative_to(data_root)
            video_id = str(parent_rel)
        else:
            video_id = str(full_p.relative_to(data_root))

        records.append(
            {
                "path": str(full_p),
                "video_id": video_id,
                "split": split,
                "subject_id": subject_id,
                "session_id": session_id,
                "category": category,
                "binary_label": binary_label,
                "type_id": parsed["type_id"] if parsed else "",
                "pai_id": parsed["pai_id"] if parsed else "",
            }
        )

    if missing_split > 0:
        raise ValueError(
            f"Found {missing_split} media files without an official train/dev/eval split folder.\n"
            "Do NOT randomly split frames or videos. Please provide the official WMCA "
            "`grandtest` protocol file via `config.protocol_file`."
        )

    if unresolved_codes:
        codes_str = "\n".join(f"  - {k!r}: {v} files" for k, v in sorted(unresolved_codes.items()))
        raise ValueError(
            "Found WMCA files whose numeric type_id_pai_id or folder labels could not be "
            "unambiguously mapped to presentation categories:\n"
            f"{codes_str}\n\n"
            "To guarantee scientific accuracy (no guessed labels), please create a JSON file "
            "`pai_map.json` using the official mapping from your Idiap WMCA README and set "
            "`config.pai_map_file` to its path. Example format:\n"
            '  {\n'
            '    "0_000": "bona_fide",\n'
            '    "<type_pai_for_print>": "print",\n'
            '    "<type_pai_for_replay>": "replay",\n'
            '    "<type_pai_for_rigid>": "rigidmask",\n'
            '    "<type_pai_for_flexible>": "flexiblemask",\n'
            '    "<type_pai_for_paper>": "papermask",\n'
            '    "<type_pai_for_fakehead>": "fakehead",\n'
            '    "<type_pai_for_glasses>": "glasses"\n'
            '  }'
        )

    return pd.DataFrame(records)


def verify_identity_disjoint(manifest: pd.DataFrame) -> Dict[str, int]:
    """Verify strictly zero subject-identity overlap between train, val, and test."""
    splits_present = set(manifest["split"].unique())
    required = {"train", "val", "test"}
    if not required.issubset(splits_present):
        raise ValueError(
            f"Manifest is missing required splits. Found {sorted(splits_present)}, "
            f"expected {sorted(required)}."
        )

    split_ids = {
        sp: set(manifest.loc[manifest["split"] == sp, "subject_id"].astype(str).unique())
        for sp in ("train", "val", "test")
    }

    overlaps = {
        "train_val": split_ids["train"] & split_ids["val"],
        "train_test": split_ids["train"] & split_ids["test"],
        "val_test": split_ids["val"] & split_ids["test"],
    }
    bad = {k: sorted(v) for k, v in overlaps.items() if len(v) > 0}
    if bad:
        raise ValueError(
            "IDENTITY LEAKAGE DETECTED across dataset splits!\n"
            f"Overlapping subject_ids: {bad}\n"
            "Training aborted to preserve protocol validity."
        )

    return {
        "train_subjects": len(split_ids["train"]),
        "val_subjects": len(split_ids["val"]),
        "test_subjects": len(split_ids["test"]),
    }


def _sample_frame_indices(total_frames: int, frames_per_video: int, mode: str) -> List[int]:
    if total_frames <= 0:
        return []
    if mode == "all" or total_frames <= frames_per_video:
        return list(range(total_frames))
    idxs = np.linspace(0, total_frames - 1, num=frames_per_video, dtype=int)
    return sorted(set(int(i) for i in idxs))


def build_frame_manifest(
    cfg: ProjectConfig,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Build verified video-level and frame-level manifests from WMCA.

    Returns:
        video_manifest: one row per video/presentation file (or image)
        frame_manifest: one row per sampled frame to stream during train/eval
        subject_stats:  counts of disjoint subject IDs per split
    """
    data_root = Path(cfg.data_root)
    if not data_root.exists():
        raise FileNotFoundError(
            f"WMCA data root not found: {data_root}. Follow Section 3 setup instructions."
        )

    pai_map = load_pai_map(cfg.pai_map_file if cfg.pai_map_file else None)
    bbox_map = load_bbox_annotations(cfg.bbox_file if cfg.bbox_file else None)

    if cfg.protocol_file:
        video_df = _load_manifest_from_protocol_file(Path(cfg.protocol_file), data_root, pai_map)
    else:
        video_df = _discover_manifest_from_folders(data_root, pai_map)

    if video_df.empty:
        raise ValueError(f"Empty manifest built from {data_root}.")

    subject_stats = verify_identity_disjoint(video_df)

    frame_rows: List[Dict[str, object]] = []
    for row in video_df.itertuples(index=False):
        p = Path(row.path)
        n_frames = get_media_frame_count(p)
        frame_idxs = _sample_frame_indices(n_frames, cfg.frames_per_video, cfg.frame_sampling)
        for fidx in frame_idxs:
            bbox = (
                bbox_map.get((str(p), fidx))
                or bbox_map.get((row.video_id, fidx))
                or bbox_map.get((str(p), 0))
                or bbox_map.get((row.video_id, 0))
                or try_read_hdf5_bbox(p, fidx)
            )
            frame_rows.append(
                {
                    "path": str(p),
                    "frame_idx": int(fidx),
                    "video_id": row.video_id,
                    "split": row.split,
                    "subject_id": str(row.subject_id),
                    "session_id": str(row.session_id),
                    "category": row.category,
                    "binary_label": int(row.binary_label),
                    "bbox_x1": bbox[0] if bbox else -1,
                    "bbox_y1": bbox[1] if bbox else -1,
                    "bbox_x2": bbox[2] if bbox else -1,
                    "bbox_y2": bbox[3] if bbox else -1,
                }
            )

    frame_df = pd.DataFrame(frame_rows)
    if verbose:
        print_split_summary(video_df, frame_df, subject_stats, cfg.mask_3d_categories)
    return video_df, frame_df, subject_stats


def print_split_summary(
    video_df: pd.DataFrame,
    frame_df: pd.DataFrame,
    subject_stats: Dict[str, int],
    mask_3d_categories: Sequence[str],
) -> None:
    """Display exact bona fide, attack, category, and 3D-mask counts per split."""
    mask_set = {c.lower() for c in mask_3d_categories}
    print("=" * 72)
    print("WMCA VERIFIED SPLIT SUMMARY (IDENTITY-DISJOINT CHECK PASSED)")
    print("=" * 72)
    for sp in ("train", "val", "test"):
        v_sub = video_df[video_df["split"] == sp]
        f_sub = frame_df[frame_df["split"] == sp]
        n_live_v = int((v_sub["binary_label"] == 1).sum())
        n_atk_v = int((v_sub["binary_label"] == 0).sum())
        n_3d_v = int(v_sub["category"].str.lower().isin(mask_set).sum())
        n_live_f = int((f_sub["binary_label"] == 1).sum())
        n_atk_f = int((f_sub["binary_label"] == 0).sum())
        n_3d_f = int(f_sub["category"].str.lower().isin(mask_set).sum())
        subj_n = subject_stats.get(f"{sp}_subjects", 0)
        print(
            f"[{sp.upper():<5}] Subjects={subj_n:>2} | "
            f"Files: total={len(v_sub):>4} (live={n_live_v:>3}, attack={n_atk_v:>3}, 3D-mask={n_3d_v:>3}) | "
            f"Frames: total={len(f_sub):>5} (live={n_live_f:>4}, attack={n_atk_f:>4}, 3D-mask={n_3d_f:>4})"
        )
    print("-" * 72)
    print("Category breakdown (sampled frames):")
    ct = pd.crosstab(frame_df["category"], frame_df["split"], margins=True)
    print(ct.to_string())
    print("-" * 72)
    print(f"Configured 3D-mask categories: {sorted(mask_set)}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 4. Face cropping (supplied box or cited pretrained detector)
# ---------------------------------------------------------------------------

class FaceCropper:
    """Crop RGB faces using supplied bboxes or an optional pretrained detector.

    NOTE: Any pretrained detector (MTCNN / Haar cascade) is used strictly for
    face localization and is NEVER trained on liveness labels.
    """

    def __init__(
        self,
        assume_precropped: bool = True,
        detector_name: str = "mtcnn",
        bbox_margin: float = 0.10,
        device: Optional[torch.device] = None,
    ) -> None:
        self.assume_precropped = assume_precropped
        self.detector_name = detector_name.lower()
        self.bbox_margin = float(bbox_margin)
        self.device = device or torch.device("cpu")
        self._detector = None

    def _lazy_init_detector(self) -> None:
        if self._detector is not None or self.assume_precropped:
            return
        if self.detector_name == "mtcnn":
            try:
                from facenet_pytorch import MTCNN  # type: ignore
                self._detector = MTCNN(keep_all=False, device=self.device)
                return
            except ImportError:
                print(
                    "Warning: `facenet-pytorch` not installed; falling back to OpenCV Haar cascade."
                )
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        self._detector = cascade
        self.detector_name = "haar"

    @staticmethod
    def _clip_and_crop(
        img_rgb: np.ndarray,
        box: Tuple[int, int, int, int],
        margin: float,
    ) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        mx, my = int(round(bw * margin)), int(round(bh * margin))
        cx1 = max(0, x1 - mx)
        cy1 = max(0, y1 - my)
        cx2 = min(w, x2 + mx)
        cy2 = min(h, y2 + my)
        if cx2 <= cx1 or cy2 <= cy1:
            return img_rgb
        return img_rgb[cy1:cy2, cx1:cx2]

    def crop(
        self,
        img_rgb: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        if bbox is not None and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            return self._clip_and_crop(img_rgb, bbox, self.bbox_margin)
        if self.assume_precropped:
            return img_rgb

        self._lazy_init_detector()
        if self.detector_name == "mtcnn" and self._detector is not None:
            boxes, _ = self._detector.detect(Image.fromarray(img_rgb))
            if boxes is not None and len(boxes) > 0:
                x1, y1, x2, y2 = (int(round(v)) for v in boxes[0][:4])
                return self._clip_and_crop(img_rgb, (x1, y1, x2, y2), self.bbox_margin)
        elif self.detector_name == "haar" and self._detector is not None:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            faces = self._detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            if len(faces) > 0:
                # Choose largest detected face
                x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                return self._clip_and_crop(img_rgb, (int(x), int(y), int(x + fw), int(y + fh)), self.bbox_margin)

        # Fallback: full frame if no face detected
        return img_rgb


# ---------------------------------------------------------------------------
# 5. Transforms (augmentation ONLY on train split)
# ---------------------------------------------------------------------------

def build_transforms(image_size: int = 112) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform).

    Training augmentation uses ONLY geometric and photometric transforms.
    Never copies attacks into the live class or synthesizes mask textures.
    Validation and test transforms perform ONLY resize to 112x112 and scaling to [0, 1].
    """
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=10.0,
                translate=(0.05, 0.05),
                scale=(0.92, 1.08),
            ),
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.20,
                hue=0.04,
            ),
            transforms.ToTensor(),  # Scales uint8 [0, 255] -> float32 [0, 1]
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # Scales uint8 [0, 255] -> float32 [0, 1]
        ]
    )
    return train_tf, eval_tf


# ---------------------------------------------------------------------------
# 6. Lazy-loading PyTorch Dataset
# ---------------------------------------------------------------------------

class WMCAFrameDataset(Dataset):
    """Streaming PyTorch Dataset over a verified WMCA frame manifest."""

    def __init__(
        self,
        frame_df: pd.DataFrame,
        transform: transforms.Compose,
        cropper: Optional[FaceCropper] = None,
    ) -> None:
        self.df = frame_df.reset_index(drop=True).copy()
        self.transform = transform
        self.cropper = cropper or FaceCropper(assume_precropped=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        img_rgb = load_rgb_frame(row["path"], int(row["frame_idx"]))

        bbox: Optional[Tuple[int, int, int, int]] = None
        if int(row["bbox_x2"]) > int(row["bbox_x1"]) and int(row["bbox_y2"]) > int(row["bbox_y1"]):
            bbox = (
                int(row["bbox_x1"]),
                int(row["bbox_y1"]),
                int(row["bbox_x2"]),
                int(row["bbox_y2"]),
            )

        face_rgb = self.cropper.crop(img_rgb, bbox=bbox)
        pil_img = Image.fromarray(face_rgb)
        tensor_x = self.transform(pil_img)

        bbox_tensor = torch.tensor(
            list(bbox) if bbox is not None else [-1, -1, -1, -1],
            dtype=torch.int64,
        )

        return {
            "image": tensor_x,
            "label": torch.tensor(float(row["binary_label"]), dtype=torch.float32),
            "category": str(row["category"]),
            "video_id": str(row["video_id"]),
            "subject_id": str(row["subject_id"]),
            "path": str(row["path"]),
            "frame_idx": int(row["frame_idx"]),
            "bbox": bbox_tensor,
        }
