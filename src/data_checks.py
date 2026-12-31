"""Check presentation provenance before fitting or loading a model."""
import hashlib
from pathlib import Path

from src.simulation_v2 import VERSION, plan


def verify_media(root, rows, source):
    """Bind a run to file contents and reject reused media and inconsistent lineage."""
    root = Path(root).resolve()
    files, parents, instruments = set(), {}, {}
    digest = hashlib.sha256()
    expected = {}
    if source == VERSION:
        for split, category, index, subject in plan():
            path = f"{split}/{category}/{subject.subject_id}-{index:03d}.npy"
            expected[path] = (split, subject.subject_id, category)
    for row in rows:
        path = Path(row["path"])
        media = (root / path).resolve()
        if path.is_absolute() or not media.is_relative_to(root) or not media.is_file():
            raise ValueError("Expected an existing relative path inside the data root")
        split, uid, category = [row[k].strip() for k in ("split", "subject_id", "category")]
        if source == VERSION:
            if (expected.pop(path.as_posix(), None) != (split, uid, category)
                    or row.get("label") != str(int(category == "bona_fide")) or not row.get("sha256")):
                raise ValueError("Unexpected simulation assignment or missing checksum")
        if source != VERSION and path.suffix.lower() == ".npy":
            raise ValueError("NumPy clips are reserved for simulation_v2")
        parent = (row.get("parent_id") or "").strip()
        instrument = (row.get("instrument_id") or "").strip()
        if "parent_id" in row and not parent:
            raise ValueError("Each row needs a parent_id when that column is supplied")
        if parent:
            origin = (uid, split, category, row["label"])
            if parent in parents and split not in {"train", "training", "tr"}:
                raise ValueError("Use one original presentation per validation or test parent")
            if parents.setdefault(parent, origin) != origin:
                raise ValueError("Derivatives must retain identity, split and label")
        if instrument and instruments.setdefault(instrument, split) != split:
            raise ValueError("Attack instrument shared across splits")
        sha = hashlib.sha256()
        with media.open("rb") as file:
            for block in iter(lambda: file.read(1024*1024), b""):
                sha.update(block)
        if sha.digest() in files:
            raise ValueError("Duplicate media under different paths")
        if row.get("sha256") and sha.hexdigest() != row["sha256"]:
            raise ValueError("Media checksum mismatch")
        files.add(sha.digest())
        digest.update(sha.digest())
    if expected:
        raise ValueError("Incomplete simulation manifest")
    return digest.hexdigest()
